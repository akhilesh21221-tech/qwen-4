# Qwen4 plugins

OnDemand REST plugins backed by Mohammed Omer's self-hosted Qwen4. Tested on 2026-12-08.

## The endpoint (from `GET /v1/models`)

| | |
|---|---|
| URL | Set `QWEN_URL` in `.env`. It's Omer's Cloudflare quick tunnel, which isn't published here and changes on every restart |
| Server | **llama.cpp** (`owned_by: llamacpp`), not vLLM |
| Model id | `qwen4` |
| Weights | `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF (Unsloth dynamic 4-bit; llama.cpp reports ftype Q4_K_M), 36.2 GB |
| Parallel slots | 4 (`/props` `total_slots`): up to 4 requests are processed at once, the rest queue |
| Context | **32,768** tokens configured (`n_ctx`); model trained for 1,048,576 |
| Input / output | text, image, video → text only |
| Auth | none |
| Speed | ~60–95 tokens/s generation, ~1.2 s to first token |

## Capability results (direct to Qwen, `test_qwen4.py`)

| Capability | Works? | Notes |
|---|---|---|
| Chat | yes | Reasoning is **on by default** (`message.reasoning_content`) |
| Image, base64 | yes | Read "INVOICE #4471 AED 2,350" exactly; 3.9 s |
| Image, https URL | **no** | llama.cpp built without SSL: `HTTPS is not supported` |
| Image, plain http URL | yes | fetched by the server |
| JSON mode / JSON schema | yes | `response_format` `json_object` and `json_schema` both return valid JSON |
| Tool result round trip | yes | Uses the tool output in its answer |
| Arabic | yes | Send the body as a UTF-8 file (`--data-binary @file.json`); typing Arabic on the Windows command line garbles it |
| Video (`video_url` / `input_video`) | **no** | `Failed to load image or audio file`, even though `/v1/models` lists video |
| Video as frames | yes | 12 frames at 2 fps: "a red square moves left to right"; 5.9 s |
| Reasoning off | yes | `chat_template_kwargs.enable_thinking=false`; 1 s, but **wrong answer** (3 h 5 min) |
| Reasoning low / high | yes | `chat_template_kwargs.reasoning_effort` and the top-level `reasoning_effort` both work; correct answer (3 h 14 min); 1.8–2.7 s |
| Scene generation | yes | Writes a working three.js page; 3–6k tokens, 50–65 s |
| Tool calling | yes | Returns `tool_calls: get_weather {"city":"Dubai"}`, `finish_reason: tool_calls` |
| Streaming | yes | First token 1.2 s |

Full responses are in `results/`.

## Why there is a gateway (`server.py`)

The plugins call this gateway, not Qwen directly:
- **Media:** it downloads `https://` images and videos itself, because llama.cpp can't, and it turns video into frames at 2 fps with ffmpeg.
- **Simpler requests:** it takes flat parameters. OnDemand agents can't build nested multimodal messages or base64 data.
- **Publishing:** it adds the `x-api-key` auth and the `/privacy` page that OnDemand requires.
- **Scene links:** it stores generated scenes and returns a viewable `scene_url`.

| Plugin | Path | Conversation starters |
|---|---|---|
| Qwen4 Image Analysis | `POST /v1/image/analyze` | in `server.py` `PLUGINS` |
| Qwen4 Video Analysis | `POST /v1/video/analyze` | |
| Qwen4 Reasoning Chat | `POST /v1/reasoning/chat` | |
| Qwen4 Scene Generator | `POST /v1/scene/generate` | |

Tool calling isn't a plugin. It's a model capability, and the ragv5 check means registering Qwen as an LLM there.

Each plugin has one path, which is well under the 30-path limit. The schemas are in `openapi/*.json`. Replace the server URL in them, or fetch the schema from the running gateway at `GET /openapi/<image|video|reasoning|scene>.json`, which fills in `PUBLIC_BASE_URL`.

## Run and test

```bash
python server.py --port 8095            # reads PLUGIN_API_KEY from .env (gitignored)
python test_plugins.py                  # 8/8 PASS (needs: python -m http.server 8096 in assets/ for the video case)
python test_qwen4.py                    # direct capability tests against Qwen
```

## Gateway curls

```bash
G=http://127.0.0.1:8095; K=<PLUGIN_API_KEY from .env>
curl -s $G/v1/image/analyze  -H "x-api-key: $K" -H "Content-Type: application/json" -d '{"image_url":"https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg","prompt":"What animal is this?"}'
curl -s $G/v1/video/analyze  -H "x-api-key: $K" -H "Content-Type: application/json" -d '{"video_url":"https://<public>/clip.mp4","prompt":"Summarise with timestamps"}'
curl -s $G/v1/reasoning/chat -H "x-api-key: $K" -H "Content-Type: application/json" -d '{"prompt":"Is 1001 prime?","reasoning_effort":"high","include_reasoning":true}'
curl -s $G/v1/scene/generate -H "x-api-key: $K" -H "Content-Type: application/json" -d '{"prompt":"a low-poly desert at sunset","style":"low-poly"}'
```

## Direct Qwen curls (verified)

```bash
Q=$QWEN_URL   # from .env
# image (base64 only: https URLs fail on this build)
IMG=$(base64 -w0 assets/test.png)
curl -s $Q/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","max_tokens":1024,
 "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,'"$IMG"'"}},{"type":"text","text":"Describe and read the text"}]}]}'
# reasoning effort: off | low | high | xhigh
curl -s $Q/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","max_tokens":4096,
 "messages":[{"role":"user","content":"Is 1001 prime?"}],"chat_template_kwargs":{"reasoning_effort":"high"}}'
curl -s $Q/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","max_tokens":1024,
 "messages":[{"role":"user","content":"Is 1001 prime?"}],"chat_template_kwargs":{"enable_thinking":false}}'
# tool calling
curl -s $Q/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4","max_tokens":1024,
 "messages":[{"role":"user","content":"Weather in Dubai?"}],"tool_choice":"auto",
 "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'
```

## Open items for Omer and M S
- **Omer:** rebuild llama.cpp with OpenSSL, so `https://` image URLs work without the gateway.
- **Omer:** check whether video input can be enabled (`/v1/models` lists it, but requests are rejected).
- **Omer:** consider a larger `--ctx-size`. 32k limits long video and long documents.
- **Omer:** set up a stable URL instead of the quick tunnel, and an API key.
- **M S:** this model can't generate images or video. "Generation" here means scene code. Real image or video generation needs a separate diffusion or video model.
