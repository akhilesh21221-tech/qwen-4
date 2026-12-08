"""Capability tests for the Qwen4 endpoint (llama.cpp, OpenAI-compatible).

  python test_qwen4.py [--url URL] [--only name1,name2]
Writes results/<name>.json (full response) and results/summary.json.
"""
import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_URL = next((l.split("=", 1)[1].strip() for l in open(os.path.join(HERE, ".env"), encoding="utf8")
                    if l.startswith("QWEN_URL=")), "") if os.path.exists(os.path.join(HERE, ".env")) else ""
MODEL = "qwen4"
PUBLIC_IMG = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/640px-Cat03.jpg"


def b64(path, mime):
    with open(os.path.join(HERE, "assets", path), "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


def post(url, body, timeout=600):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
            return r.status, data, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:1000]}, time.perf_counter() - t0


def stream(url, body, timeout=300):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps({**body, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; text = ""; reasoning = ""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:]).get("choices", [{}])
            delta = d[0].get("delta", {}) if d else {}
            piece = delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            if (piece or delta.get("reasoning_content")) and first is None:
                first = time.perf_counter() - t0
            text += piece
    return 200, {"content": text, "reasoning_chars": len(reasoning)}, time.perf_counter() - t0, first


def user(*parts):
    return [{"role": "user", "content": list(parts) if len(parts) > 1 or not isinstance(parts[0], str) else parts[0]}]


def img(u):
    return {"type": "image_url", "image_url": {"url": u}}


def txt(t):
    return {"type": "text", "text": t}


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
PUZZLE = ("A train leaves at 9:40 and arrives at 13:15. It stopped 3 times for 7 minutes each. "
          "What was the total moving time? Give just the answer.")
SCENE_SYS = ("You generate one self-contained HTML file that renders the requested scene with three.js "
             "loaded from https://unpkg.com/three@0.160.0/build/three.module.js via an import map. "
             "Output only the HTML document, no explanation, no markdown fences.")


def cases():
    return {
        "chat_basic": {"messages": user("Hello, who are you?"), "max_tokens": 1024},
        "image_base64": {"messages": user(img(b64("test.png", "image/png")),
                                          txt("Describe the shapes, their colours, and read any text exactly.")),
                         "max_tokens": 1024},
        "image_url": {"messages": user(img(PUBLIC_IMG), txt("Describe this image in one paragraph.")), "max_tokens": 1024},
        "video_base64": {"messages": user({"type": "video_url", "video_url": {"url": b64("test_move.mp4", "video/mp4")}},
                                          txt("What moves in this video, and in which direction?")),
                         "max_tokens": 1024},
        "reasoning_off": {"messages": user(PUZZLE), "max_tokens": 4096,
                          "chat_template_kwargs": {"enable_thinking": False}},
        "reasoning_effort_low": {"messages": user(PUZZLE), "max_tokens": 4096,
                                 "chat_template_kwargs": {"reasoning_effort": "low"}},
        "reasoning_effort_high": {"messages": user(PUZZLE), "max_tokens": 8192,
                                  "chat_template_kwargs": {"reasoning_effort": "high"}},
        "reasoning_effort_param": {"messages": user(PUZZLE), "max_tokens": 8192, "reasoning_effort": "low"},
        "scene_generation": {"messages": [{"role": "system", "content": SCENE_SYS},
                                          {"role": "user", "content": "A low-poly desert at sunset with a slowly orbiting camera, three cacti and a glowing sun."}],
                             "max_tokens": 12000, "chat_template_kwargs": {"enable_thinking": False}},
        "tool_calling": {"messages": user("What is the weather in Dubai right now?"), "tools": TOOLS,
                         "tool_choice": "auto", "max_tokens": 1024},
    }


def summarize(name, status, data, secs):
    s = {"case": name, "http": status, "secs": round(secs, 2)}
    if status != 200 or "choices" not in data:
        s["error"] = str(data.get("error", data))[:400]
        return s
    m = data["choices"][0]["message"]
    u = data.get("usage", {})
    t = data.get("timings", {})
    s.update(finish=data["choices"][0].get("finish_reason"), prompt_tokens=u.get("prompt_tokens"),
             completion_tokens=u.get("completion_tokens"), tok_per_s=round(t.get("predicted_per_second", 0), 1),
             reasoning_chars=len(m.get("reasoning_content") or ""),
             content=(m.get("content") or "")[:500])
    if m.get("tool_calls"):
        s["tool_calls"] = [c["function"] for c in m["tool_calls"]]
    return s


def main():
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("QWEN_URL", DEFAULT_URL))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    out = []
    for name, body in cases().items():
        if only and name not in only:
            continue
        status, data, secs = post(a.url, {"model": MODEL, **body})
        with open(os.path.join(HERE, "results", f"{name}.json"), "w", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        s = summarize(name, status, data, secs)
        if name == "scene_generation" and status == 200:
            html = data["choices"][0]["message"].get("content") or ""
            html = html.strip().removeprefix("```html").removeprefix("```").removesuffix("```").strip()
            with open(os.path.join(HERE, "results", "scene.html"), "w", encoding="utf8") as f:
                f.write(html)
            s["content"] = f"{len(html)} chars of HTML -> results/scene.html"
        print(json.dumps(s, ensure_ascii=False), flush=True)
        out.append(s)
    if not only or "streaming" in only:
        try:
            status, data, secs, first = stream(a.url, {"model": MODEL, "messages": user("Explain tensor parallelism in 3 sentences."),
                                                       "max_tokens": 1024})
            s = {"case": "streaming", "http": status, "secs": round(secs, 2), "first_token_s": round(first or 0, 2),
                 "reasoning_chars": data["reasoning_chars"], "content": data["content"][:300]}
        except Exception as e:  # noqa
            s = {"case": "streaming", "error": repr(e)[:300]}
        print(json.dumps(s, ensure_ascii=False), flush=True)
        out.append(s)
    with open(os.path.join(HERE, "results", "summary.json"), "w", encoding="utf8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
