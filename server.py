"""Qwen4 plugin gateway: simple REST endpoints for OnDemand plugins in front of the Qwen4 llama.cpp server.

Why a gateway instead of calling Qwen directly from the plugin:
  - the llama.cpp build cannot fetch https:// media (no SSL) -> we download and send base64
  - it rejects video input -> we sample frames with ffmpeg (2 fps, capped) and send them as images
  - OnDemand agents fill flat parameters well; nested multimodal message arrays and base64 they cannot
  - OnDemand publishing needs an auth key and a privacy policy URL

Env (or .env next to this file):
  QWEN_URL           upstream Qwen4 OpenAI-compatible base URL (required)
  QWEN_MODEL         default qwen4
  PLUGIN_API_KEY     if set, every /v1 call must send it in the x-api-key header
  PUBLIC_BASE_URL    public URL of this gateway (used in schemas and scene links)

Routes:
  POST /v1/image/analyze     {image_url | image_base64, prompt, reasoning_effort}
  POST /v1/video/analyze     {video_url, prompt, fps, max_frames, reasoning_effort}
  POST /v1/reasoning/chat    {prompt, reasoning_effort, include_reasoning, system}
  POST /v1/scene/generate    {prompt, style}  -> scene_url (rendered HTML page) + html
  GET  /scenes/<id>.html     generated scene pages
  GET  /openapi/<plugin>.json   plugin = image | video | reasoning | scene | all
  GET  /privacy, /health
"""
import argparse
import base64
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env():
    p = os.path.join(HERE, ".env")
    if os.path.exists(p):
        for line in open(p, encoding="utf8"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip().strip('"'))


load_env()
QWEN_URL = os.environ.get("QWEN_URL", "").rstrip("/")
MODEL = os.environ.get("QWEN_MODEL", "qwen4")
API_KEY = os.environ.get("PLUGIN_API_KEY", "")
API_KEY_HEADER = "x-api-key"
SCENE_DIR = os.path.join(HERE, "scenes")
MAX_MEDIA_BYTES = 50 * 1024 * 1024
EFFORTS = ["off", "low", "high", "xhigh"]
os.makedirs(SCENE_DIR, exist_ok=True)

PRIVACY_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Qwen4 plugins privacy policy</title></head>
<body style="font-family:sans-serif;max-width:720px;margin:40px auto;line-height:1.5">
<h1>Qwen4 plugins privacy policy</h1>
<p>These test plugins send the prompt, and any image or video you provide, to a self-hosted Qwen4 model
operated by the On-Demand engineering team. Media is downloaded only to answer the request and is deleted
immediately afterwards. Generated scene pages are stored on the gateway so they can be viewed, and are removed
when the test environment is reset. No data is sold or shared with third parties. Contact the On-Demand
engineering team to request deletion.</p></body></html>"""


class ApiError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg); self.status = status


# ---------- upstream ----------
def effort_kwargs(effort):
    effort = (effort or "low").lower()
    if effort not in EFFORTS:
        raise ApiError(400, f"reasoning_effort must be one of {EFFORTS}")
    return {"enable_thinking": False} if effort == "off" else {"reasoning_effort": effort}


def qwen(messages, effort="low", max_tokens=2048, timeout=600, attempts=2):
    """Call Qwen; retry once if the stream is cut off before the model finishes."""
    for attempt in range(attempts):
        try:
            return _qwen_once(messages, effort, max_tokens, timeout)
        except ApiError as e:
            if not getattr(e, "incomplete", False) or attempt == attempts - 1:
                raise
            print(f"{time.strftime('%H:%M:%S')} upstream stream cut off, retrying", file=sys.stderr, flush=True)


def _qwen_once(messages, effort, max_tokens, timeout):
    # Streamed so bytes keep flowing: proxies such as Cloudflare drop requests idle for ~100 s (HTTP 524).
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": effort_kwargs(effort)}
    req = urllib.request.Request(QWEN_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    answer, reasoning, finish, usage, timings = [], [], None, {}, {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("error"):
                    raise ApiError(502, f"Qwen upstream error: {str(chunk['error'])[:300]}")
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    answer.append(d.get("content") or "")
                    reasoning.append(d.get("reasoning_content") or "")
                    finish = ch.get("finish_reason") or finish
    except urllib.error.HTTPError as e:
        raise ApiError(502, f"Qwen upstream HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ApiError(504, f"Qwen upstream unreachable: {e}")
    if finish is None:
        err = ApiError(502, "Qwen stream ended before the model finished (connection dropped); please retry")
        err.incomplete = True
        raise err
    return {"answer": "".join(answer).strip(), "reasoning": "".join(reasoning), "finish_reason": finish,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(time.perf_counter() - t0, 2),
            "tokens_per_s": round(timings.get("predicted_per_second", 0), 1)}


# ---------- media ----------
def fetch(url):
    if not re.match(r"^https?://", url or ""):
        raise ApiError(400, "url must start with http:// or https://")
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-plugin-gateway/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read(MAX_MEDIA_BYTES + 1)
            ctype = r.headers.get("Content-Type", "").split(";")[0]
    except Exception as e:  # noqa
        raise ApiError(400, f"could not download media: {e}")
    if len(data) > MAX_MEDIA_BYTES:
        raise ApiError(413, "media larger than 50 MB")
    return data, ctype


def sniff_image_mime(data, hint=""):
    if data[:8] == b"\x89PNG\r\n\x1a\n": return "image/png"
    if data[:3] == b"\xff\xd8\xff": return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP": return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"): return "image/gif"
    return hint if hint.startswith("image/") else "image/jpeg"


def image_part(b64data, mime):
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64data}"}}


def video_frames(data, fps, max_frames):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.bin")
        open(src, "wb").write(data)
        try:
            dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
                                       capture_output=True, text=True, timeout=30).stdout.strip() or 0)
        except ValueError:
            dur = 0
        if dur <= 0:
            raise ApiError(400, "could not read the video (unsupported format?)")
        eff_fps = min(fps, max_frames / dur)  # keep the requested rate unless that exceeds max_frames
        p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", src, "-vf",
                            f"fps={eff_fps:.4f},scale='min(640,iw)':-2", "-frames:v", str(max_frames),
                            "-q:v", "4", os.path.join(d, "f%04d.jpg")], capture_output=True, text=True, timeout=180)
        files = sorted(glob.glob(os.path.join(d, "f*.jpg")))
        if p.returncode or not files:
            raise ApiError(400, f"frame extraction failed: {p.stderr[:200]}")
        return [base64.b64encode(open(f, "rb").read()).decode() for f in files], dur, eff_fps


# ---------- handlers ----------
def image_analyze(b):
    prompt = b.get("prompt") or "Describe this image in detail."
    if b.get("image_base64"):
        raw = b["image_base64"].split(",", 1)[-1]
        try:
            data = base64.b64decode(raw, validate=False)
        except Exception:
            raise ApiError(400, "image_base64 is not valid base64")
        mime = sniff_image_mime(data)
    elif b.get("image_url"):
        data, ctype = fetch(b["image_url"])
        mime = sniff_image_mime(data, ctype); raw = base64.b64encode(data).decode()
    else:
        raise ApiError(400, "send image_url or image_base64")
    r = qwen([{"role": "user", "content": [image_part(raw, mime), {"type": "text", "text": prompt}]}],
             b.get("reasoning_effort", "low"), int(b.get("max_tokens", 2048)))
    r.pop("reasoning", None)
    return r


def video_analyze(b):
    if not b.get("video_url"):
        raise ApiError(400, "video_url is required")
    fps = max(0.1, min(float(b.get("fps", 2)), 4))
    max_frames = max(2, min(int(b.get("max_frames", 24)), 48))
    data, _ = fetch(b["video_url"])
    frames, dur, eff = video_frames(data, fps, max_frames)
    prompt = b.get("prompt") or "Summarise what happens in this video."
    text = (f"These are {len(frames)} frames sampled in order at {eff:.2f} frames per second from a "
            f"{dur:.1f} second video (frame n is at about n/{eff:.2f} s). {prompt}")
    r = qwen([{"role": "user", "content": [image_part(f, "image/jpeg") for f in frames] + [{"type": "text", "text": text}]}],
             b.get("reasoning_effort", "off"), int(b.get("max_tokens", 2048)))
    r.pop("reasoning", None)
    r.update(video_duration_s=round(dur, 2), frames_sent=len(frames), sample_fps=round(eff, 3))
    return r


def reasoning_chat(b):
    if not b.get("prompt"):
        raise ApiError(400, "prompt is required")
    msgs = ([{"role": "system", "content": b["system"]}] if b.get("system") else []) + [{"role": "user", "content": b["prompt"]}]
    effort = b.get("reasoning_effort", "low")
    r = qwen(msgs, effort, int(b.get("max_tokens", 8192)))
    r["reasoning_effort"] = effort
    r["reasoning_chars"] = len(r["reasoning"])
    if not b.get("include_reasoning"):
        r.pop("reasoning")
    return r


SCENE_SYS = ("You generate one self-contained HTML file that renders the requested scene in real time with three.js "
             "(import it from https://unpkg.com/three@0.160.0/build/three.module.js via an import map). Animate it, "
             "fill the window, handle resize. Output only the HTML document: no explanation, no markdown fences.")


def scene_generate(b, base_url):
    if not b.get("prompt"):
        raise ApiError(400, "prompt is required")
    user = b["prompt"] + (f"\nVisual style: {b['style']}" if b.get("style") else "")
    r = qwen([{"role": "system", "content": SCENE_SYS}, {"role": "user", "content": user}],
             b.get("reasoning_effort", "off"), 14000, timeout=900)
    html = re.sub(r"^```(?:html)?\s*|\s*```$", "", r.pop("answer").strip())
    if "<html" not in html.lower():
        raise ApiError(502, "model did not return an HTML document")
    if "</html>" not in html.lower():
        raise ApiError(502, f"scene HTML is incomplete (finish_reason={r.get('finish_reason')}); please retry")
    sid = uuid.uuid4().hex[:12]
    open(os.path.join(SCENE_DIR, f"{sid}.html"), "w", encoding="utf8").write(html)
    r.pop("reasoning", None)
    r.update(scene_id=sid, scene_url=f"{base_url}/scenes/{sid}.html", html_chars=len(html),
             html=html if b.get("include_html") else None)
    return r


ROUTES = {"/v1/image/analyze": image_analyze, "/v1/video/analyze": video_analyze,
          "/v1/reasoning/chat": reasoning_chat, "/v1/scene/generate": scene_generate}


# ---------- OpenAPI ----------
def op(path, op_id, summary, desc, props, required, resp_props):
    return path, {"post": {
        "operationId": op_id, "summary": summary, "description": desc,
        "requestBody": {"required": True, "content": {"application/json": {"schema": {
            "type": "object", "properties": props, "required": required}}}},
        "responses": {"200": {"description": "OK", "content": {"application/json": {"schema": {
            "type": "object", "properties": resp_props}}}},
            "default": {"description": "Error", "content": {"application/json": {"schema": {
                "type": "object", "properties": {"error": {"type": "string"}}}}}}}}}


EFFORT_PROP = lambda default, extra="": {"type": "string", "enum": EFFORTS, "default": default,  # noqa: E731
                                          "description": "How much the model thinks before answering: off (fastest), low, high, xhigh (slowest, most careful)." + extra}
COMMON_RESP = {"answer": {"type": "string"}, "latency_s": {"type": "number"}, "prompt_tokens": {"type": "integer"},
               "completion_tokens": {"type": "integer"}, "tokens_per_s": {"type": "number"}, "finish_reason": {"type": "string"}}

PLUGINS = {
    "image": ("Qwen4 Image Analysis", "Describe, read text from (OCR), or answer questions about an image using the self-hosted Qwen4 vision model.",
              [op("/v1/image/analyze", "analyzeImage", "Analyze an image",
                  "Send a public image URL (or base64) and an instruction; returns the model's text answer. Example: 'What does this invoice say?' with an image link.",
                  {"image_url": {"type": "string", "description": "Public http(s) URL of a JPEG, PNG, WEBP or GIF image."},
                   "image_base64": {"type": "string", "description": "Alternative to image_url: base64 image data (optionally a data: URI)."},
                   "prompt": {"type": "string", "description": "What to do with the image, e.g. 'Describe it', 'Read all text', 'Count the people'."},
                   "reasoning_effort": EFFORT_PROP("low")}, ["prompt"], COMMON_RESP)],
              ["Describe this image: https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg", "Read all the text in this invoice image"]),
    "video": ("Qwen4 Video Analysis", "Summarise or answer questions about a short video using the self-hosted Qwen4 vision model (frames sampled at up to 2 fps).",
              [op("/v1/video/analyze", "analyzeVideo", "Analyze a video",
                  "Send a public video URL (MP4/WEBM/MOV, best under 1 minute) and a question; returns a text answer based on sampled frames.",
                  {"video_url": {"type": "string", "description": "Public http(s) URL of the video file."},
                   "prompt": {"type": "string", "description": "What to find out, e.g. 'Summarise with timestamps', 'What colour is the car?'."},
                   "fps": {"type": "number", "default": 2, "description": "Frames per second to sample (max 4). Lowered automatically for long videos."},
                   "max_frames": {"type": "integer", "default": 24, "description": "Maximum frames sent to the model (2-48)."},
                   "reasoning_effort": EFFORT_PROP("off")}, ["video_url", "prompt"],
                  {**COMMON_RESP, "video_duration_s": {"type": "number"}, "frames_sent": {"type": "integer"}, "sample_fps": {"type": "number"}})],
              ["Summarise this video with timestamps: <video link>", "What happens at the end of this clip?"]),
    "reasoning": ("Qwen4 Reasoning Chat", "Ask the self-hosted Qwen4 model anything and choose how hard it thinks (off / low / high / xhigh) to compare quality against speed.",
                  [op("/v1/reasoning/chat", "reasoningChat", "Chat with adjustable reasoning",
                      "Send a prompt and a reasoning effort; returns the answer, latency and token counts. Optionally returns the model's reasoning text.",
                      {"prompt": {"type": "string", "description": "The question or task."},
                       "reasoning_effort": EFFORT_PROP("low"),
                       "include_reasoning": {"type": "boolean", "default": False, "description": "Also return the model's hidden reasoning text."},
                       "system": {"type": "string", "description": "Optional system instruction."}}, ["prompt"],
                      {**COMMON_RESP, "reasoning_effort": {"type": "string"}, "reasoning_chars": {"type": "integer"}, "reasoning": {"type": "string"}})],
                  ["Solve with high reasoning: a train leaves at 9:40, arrives 13:15 and stops 3 times for 7 minutes. Moving time?", "Explain tensor parallelism with reasoning off"]),
    "scene": ("Qwen4 Scene Generator", "Turn a text description into a live, animated 3D scene (three.js web page) written by the self-hosted Qwen4 model. Returns a link to view it.",
              [op("/v1/scene/generate", "generateScene", "Generate a 3D scene",
                  "Describe a scene; the model writes an animated three.js page and the response contains scene_url to open it. Takes 30-90 seconds.",
                  {"prompt": {"type": "string", "description": "Scene description, e.g. 'a low-poly desert at sunset with cacti and an orbiting camera'."},
                   "style": {"type": "string", "description": "Optional visual style, e.g. 'low-poly', 'neon', 'realistic lighting'."},
                   "include_html": {"type": "boolean", "default": False, "description": "Also return the full HTML source."}}, ["prompt"],
                  {"scene_url": {"type": "string"}, "scene_id": {"type": "string"}, "html_chars": {"type": "integer"},
                   "latency_s": {"type": "number"}, "completion_tokens": {"type": "integer"}, "html": {"type": "string"}})],
              ["Create a low-poly desert at sunset with three cacti", "Generate a neon city street at night with moving cars"]),
}


def build_spec(name, server_url):
    if name == "all":
        title, desc, ops = "Qwen4 Plugins", "All Qwen4 test operations.", [o for p in PLUGINS.values() for o in p[2]]
    else:
        title, desc, ops, _ = PLUGINS[name]
    spec = {"openapi": "3.0.3", "info": {"title": title, "version": "1.0.0", "description": desc},
            "servers": [{"url": server_url}], "paths": dict(ops)}
    if API_KEY:
        spec["components"] = {"securitySchemes": {"apiKey": {"type": "apiKey", "in": "header", "name": API_KEY_HEADER}}}
        spec["security"] = [{"apiKey": []}]
    return spec


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, obj, ctype="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def base_url(self):
        return os.environ.get("PUBLIC_BASE_URL") or f"http://{self.headers.get('Host', 'localhost')}"

    def do_GET(self):
        if self.path == "/privacy":
            return self._send(200, PRIVACY_HTML.encode(), "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send(200, {"ok": True, "upstream": QWEN_URL, "model": MODEL, "api_key": bool(API_KEY)})
        m = re.fullmatch(r"/openapi/(image|video|reasoning|scene|all)\.json", self.path)
        if m:
            return self._send(200, build_spec(m.group(1), self.base_url()))
        m = re.fullmatch(r"/scenes/([a-f0-9]{12})\.html", self.path)
        if m and os.path.exists(os.path.join(SCENE_DIR, m.group(1) + ".html")):
            return self._send(200, open(os.path.join(SCENE_DIR, m.group(1) + ".html"), "rb").read(), "text/html; charset=utf-8")
        self._send(404, {"error": "not found"})

    def do_POST(self):
        fn = ROUTES.get(self.path.split("?")[0])
        t0 = time.perf_counter()
        try:
            if not fn:
                raise ApiError(404, "not found")
            if API_KEY and self.headers.get(API_KEY_HEADER) != API_KEY:
                raise ApiError(401, f"unauthorized: missing or invalid {API_KEY_HEADER}")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                raise ApiError(400, "body must be JSON")
            out = fn(body, self.base_url()) if fn is scene_generate else fn(body)
            out = {k: v for k, v in out.items() if v is not None}
            status = 200
        except ApiError as e:
            status, out = e.status, {"error": str(e)}
        except Exception as e:  # noqa
            status, out = 500, {"error": f"internal error: {e}"}
        print(f"{time.strftime('%H:%M:%S')} {self.path} -> {status} in {time.perf_counter()-t0:.1f}s", file=sys.stderr, flush=True)
        self._send(status, out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    a = ap.parse_args()
    if not QWEN_URL:
        sys.exit("Set QWEN_URL in .env (see .env.example)")
    print(f"qwen4 plugin gateway on http://{a.host}:{a.port} -> {QWEN_URL} (api key {'ON' if API_KEY else 'OFF'})", file=sys.stderr, flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
