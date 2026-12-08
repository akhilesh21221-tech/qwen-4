# Qwen4 plugins for OnDemand

A gateway that exposes a self-hosted **Qwen4** model as four OnDemand REST plugins.

| Plugin | Endpoint | What it does |
|---|---|---|
| Qwen4 Image Analysis | `POST /v1/image/analyze` | Describe an image, read its text, answer questions about it |
| Qwen4 Video Analysis | `POST /v1/video/analyze` | Summarise or answer questions about a short video |
| Qwen4 Reasoning Chat | `POST /v1/reasoning/chat` | Chat with an adjustable thinking level: `off`, `low`, `high`, `xhigh` |
| Qwen4 Scene Generator | `POST /v1/scene/generate` | Turn a description into an animated three.js page and return a link to it |

The gateway downloads image and video links itself, turns videos into frames with ffmpeg, checks the `x-api-key` header, and serves the privacy page that OnDemand requires.

## Setup

Requirements: Python 3.10+ (standard library only), plus `ffmpeg` and `ffprobe` on PATH.

```bash
cp .env.example .env      # then fill it in
python server.py --port 8095
```

| `.env` variable | Meaning |
|---|---|
| `QWEN_URL` | Base URL of the Qwen4 OpenAI-compatible server (required) |
| `QWEN_MODEL` | Model id, default `qwen4` |
| `PLUGIN_API_KEY` | Value clients send in the `x-api-key` header |
| `PUBLIC_BASE_URL` | Public URL of this gateway, used in schemas and scene links |

Other routes: `GET /health`, `GET /privacy`, `GET /openapi/<image|video|reasoning|scene|all>.json`, `GET /scenes/<id>.html`.

## Usage

```bash
G=http://127.0.0.1:8095
K=<PLUGIN_API_KEY>

curl $G/v1/image/analyze  -H "x-api-key: $K" -H "Content-Type: application/json" \
  -d '{"image_url":"https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg","prompt":"What animal is this?"}'

curl $G/v1/video/analyze  -H "x-api-key: $K" -H "Content-Type: application/json" \
  -d '{"video_url":"https://<public-host>/clip.mp4","prompt":"Summarise with timestamps","fps":2,"max_frames":24}'

curl $G/v1/reasoning/chat -H "x-api-key: $K" -H "Content-Type: application/json" \
  -d '{"prompt":"Is 1001 prime?","reasoning_effort":"high","include_reasoning":true}'

curl $G/v1/scene/generate -H "x-api-key: $K" -H "Content-Type: application/json" \
  -d '{"prompt":"A low-poly desert at sunset with cacti","style":"low-poly"}'
```

## Registering on OnDemand

1. Expose the gateway publicly, e.g. `cloudflared tunnel --url http://localhost:8095`, then set `PUBLIC_BASE_URL` and restart.
2. For each plugin, create a REST plugin and paste the schema from `GET /openapi/<name>.json`.
3. Auth: API key in header `x-api-key`, with the value of `PLUGIN_API_KEY`.
4. Privacy policy URL: `<PUBLIC_BASE_URL>/privacy`.
5. Add at least one conversation starter. Examples are in `PLUGINS` in `server.py`.
