"""End-to-end tests of the plugin gateway (what OnDemand will call).

  python test_plugins.py [--base http://127.0.0.1:8095] [--media http://127.0.0.1:8096]
Reads PLUGIN_API_KEY from .env. Writes results/plugins.json.
"""
import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = next((l.split("=", 1)[1].strip() for l in open(os.path.join(HERE, ".env")) if l.startswith("PLUGIN_API_KEY=")), "")


def call(base, path, body, key=KEY):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"x-api-key": key} if key else {})})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, json.loads(r.read()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.perf_counter() - t0


def main():
    import sys; sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8095")
    ap.add_argument("--media", default="http://127.0.0.1:8096")
    a = ap.parse_args()
    png = base64.b64encode(open(os.path.join(HERE, "assets", "test.png"), "rb").read()).decode()
    cases = [
        ("auth_missing_key", "/v1/reasoning/chat", {"prompt": "hi"}, 401, ""),
        ("image_base64", "/v1/image/analyze", {"image_base64": png, "prompt": "Describe the shapes and read the text exactly."}, 200, None),
        ("image_url_https", "/v1/image/analyze", {"image_url": "https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg",
                                                  "prompt": "What animal is this and what colour is it?"}, 200, None),
        ("video_url", "/v1/video/analyze", {"video_url": a.media + "/test_move.mp4", "prompt": "What moves, and in which direction?"}, 200, None),
        ("reasoning_off", "/v1/reasoning/chat", {"prompt": "A train leaves at 9:40 and arrives at 13:15. It stopped 3 times for 7 minutes each. Total moving time? Just the answer.",
                                                 "reasoning_effort": "off"}, 200, None),
        ("reasoning_high", "/v1/reasoning/chat", {"prompt": "A train leaves at 9:40 and arrives at 13:15. It stopped 3 times for 7 minutes each. Total moving time? Just the answer.",
                                                  "reasoning_effort": "high", "include_reasoning": True}, 200, None),
        ("bad_effort", "/v1/reasoning/chat", {"prompt": "hi", "reasoning_effort": "max"}, 400, None),
        ("scene", "/v1/scene/generate", {"prompt": "A neon city street at night with moving cars and glowing signs", "style": "low-poly"}, 200, None),
    ]
    out = []
    for name, path, body, expect, key in cases:
        status, data, secs = call(a.base, path, body, KEY if key is None else key)
        row = {"case": name, "path": path, "http": status, "expected": expect, "pass": status == expect, "secs": round(secs, 1),
               **{k: (v[:300] if isinstance(v, str) else v) for k, v in data.items() if k not in ("reasoning", "html")}}
        if "reasoning" in data:
            row["reasoning_chars"] = len(data["reasoning"])
        print(json.dumps(row, ensure_ascii=False), flush=True)
        out.append(row)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "plugins.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print(f"{sum(r['pass'] for r in out)}/{len(out)} PASS")


if __name__ == "__main__":
    main()
