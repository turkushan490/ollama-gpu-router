# ollama-gpu-router

One Ollama endpoint for a machine with two GPUs: a fast one that is often busy
with other work (video encoding, image generation) and a small fallback GPU.

- Each request goes to the **fast GPU** when it has been free for a while
  (default 15 s) with enough VRAM for the model.
- Otherwise it goes to the **fallback GPU**, or to the **CPU** for models too
  big for the fallback (default above 6 GB).
- A streamed answer that started on the fallback **moves to the fast GPU** as
  soon as that one becomes free: the router stops it, loads the model on the
  fast GPU and continues the same answer from where it stopped. The client
  sees one answer with a short pause.

Runs inside the official `ollama/ollama` container: no extra container.

## How it works

`start.sh` replaces the container's entrypoint. It starts two `ollama serve`
instances on localhost (one per GPU, chosen with `CUDA_VISIBLE_DEVICES`) and
the router on the normal port (`OLLAMA_HOST`, default `0.0.0.0:11434`).

The router polls `nvidia-smi` every second for the fast GPU. That GPU counts as
busy when its encoder/decoder or (while the router is not using it) its compute
load is above 20 %, or when it lacks free VRAM for the model.

`/api/chat` and `/api/generate` can move mid-answer. They are not moved while
the model is still thinking or once it has written a tool call, and never for
requests with `format`, `raw`, `suffix`, `context` or `template`. Requests
with `options.num_gpu: 0` stay on the CPU. After a move, `eval_count` counts
the tokens of both parts. The OpenAI endpoints and embeddings
pick a GPU at the start only. `/api/ps` lists models of both instances; all
other endpoints go to the fast instance (same model folder).

## Build

```sh
docker run --rm -v "$PWD":/src -w /src -e CGO_ENABLED=0 golang:1.24-alpine \
  go build -trimpath -ldflags=-s -o ollama-gpu-router .
```

## Install (Unraid / Docker)

1. Copy `ollama-gpu-router` and `start.sh` into the Ollama config folder, e.g.
   `/mnt/user/appdata/ollama/gpu-router/` (mounted at `/root/.ollama`), and
   make both executable.
2. Add to the container's extra parameters:
   `--entrypoint=/root/.ollama/gpu-router/start.sh`
3. Optional variables:

| Variable | Meaning | Default |
|---|---|---|
| `ROUTER_FAST_GPU` | part of the fast GPU's name, e.g. `T4` | first GPU |
| `ROUTER_SLOW_GPU` | part of the fallback GPU's name, e.g. `1650` | second GPU |
| `ROUTER_ARGS` | extra flags, e.g. `-stable 15 -slow-max-gb 6` | |

Router flags: `-stable` (seconds free before use), `-busy` (load % that counts
as busy), `-slow-max-gb`, `-margin-mb` (VRAM on top of the model size).

Without two GPUs or without the binary, `start.sh` runs plain `ollama serve`.
To undo, remove the `--entrypoint` parameter.

## Logs

`docker logs ollama` shows each decision, for example:

```
/api/chat qwen3.5:4b -> NVIDIA GeForce GTX 1650 (2863 MB free, model needs 4511 MB)
/api/chat qwen3.5:4b: Tesla T4 became free, moving to it after 202 tokens
```
