# ollama-gpu-router

**Ollama for machines with more than one GPU, where the GPUs are also used by
other programs** (video encoding, image generation, games…).

This image is the official Ollama image with a small router built in. You pull
it instead of `ollama/ollama`; you do not install Ollama separately. Apps keep
talking to Ollama on the normal port `11434` and do not notice the router.

![Example of the routing](docs/example.svg)

What happens in this example:

- **A** runs on GPU 0, the first option, because it is free.
- **B** arrives while A is still being written. GPU 1 has room for the model,
  so B runs there **at the same time** instead of waiting.
- Another program (a video encode) takes GPU 0. **C** starts on GPU 1.
- GPU 0 has been free for 15 seconds again: C **moves mid-answer** to GPU 0
  and continues there. The app sees one answer.
- **D** uses a model that no free GPU has room for, so it runs on the CPU.

## What it does

You give a list of **routes** (options) in order of preference: GPUs and,
if you like, the CPU. For every request the router picks:

1. the first GPU in the list that has been **free for 15 seconds** and has
   room for the whole model;
2. if none: the free GPU that can hold the **biggest part** of the model, at
   least half of it (Ollama runs the rest on the CPU);
3. if none: the **CPU** (when `cpu` is in the list);
4. if there is no CPU route either: option 1.

**Two tasks at once:** when option 1 is already answering a request, a second
request goes to the next GPU that has room for the whole model, so both run
side by side on different GPUs. If no other GPU has room for the whole model,
the second request shares option 1 (still faster than half on the CPU).
Turn this off with `ROUTER_SPREAD=false`.

**Idle models move up:** a model left loaded on a lower option (because option 1
was busy when it was loaded) is moved to the higher GPU as soon as that GPU has
been free for the stable window with room for all of it, and nothing runs on
the model's option. It keeps its context size and keep-alive, and the old copy
is unloaded, so the next request starts on the fast GPU. Models a client asked
to run on the CPU (`num_gpu: 0`) stay there. Turn this off with
`ROUTER_IDLE_MOVE=false`. `GET /router/status` shows every option with its
loaded models and the last moves.

While an answer is being written on a lower option, the router keeps checking
the options above it. As soon as one is free for 15 seconds, it **stops the
answer, loads the model there and continues the same answer** where it stopped.
The app sees one answer with a pause of a few seconds.

A GPU counts as busy when another program uses it: compute load above 20 %
(while the router is not using it), the video encoder/decoder above 20 %, or
too little free memory for the model.

### Example: six GPUs

```
OLLAMA_ROUTES=0,1,2,3,4,5,cpu
```

`0+1` is an option too: a model that does not fit on GPU 0 is spread over both GPUs,
for example `OLLAMA_ROUTES=0,0+1,1,cpu`. The GPUs must also be options of their own.


- GPU 0 free → everything runs on GPU 0.
- GPUs 0–4 busy, GPU 5 free → GPU 5.
- All six busy → CPU.
- An answer running on GPU 5 moves to GPU 2 when GPU 2 has been free for 15 s.

Any order works, e.g. `3,0,cpu` uses GPU 3 first, then GPU 0, then the CPU,
and never GPUs 1, 2, 4 and 5.

## Which number is which GPU?

Routes use the **GPU number from `nvidia-smi`** (the same numbers as in
`nvidia-smi -L`), or the GPU's **UUID**:

```
$ nvidia-smi -L
GPU 0: Tesla T4 (UUID: GPU-1a2b...)
GPU 1: NVIDIA GeForce GTX 1650 (UUID: GPU-3c4d...)
```

`OLLAMA_ROUTES=0,1,cpu` and `OLLAMA_ROUTES=GPU-1a2b...,GPU-3c4d...,cpu` mean the
same. Numbers can change when you add or remove cards; UUIDs never change.
The log shows what each option became, for example:

```
option 1: GPU 0 (Tesla T4)
option 2: GPU 1 (NVIDIA GeForce GTX 1650)
option 3: CPU
```

Only NVIDIA GPUs are supported (it uses `nvidia-smi`).

## Install

```sh
docker run -d --name ollama --gpus all \
  -p 11434:11434 \
  -v /path/to/ollama:/root/.ollama \
  -e OLLAMA_ROUTES=0,1,cpu \
  ghcr.io/turkushan490/ollama-gpu-router:latest
```

The volume is the same folder plain Ollama uses, so existing models keep working.
To go back to plain Ollama, use the `ollama/ollama` image with the same volume.

## Settings

| Variable | Meaning | Default |
|---|---|---|
| `OLLAMA_ROUTES` | routes in order: GPU numbers or UUIDs, `0+1` for a model spread over two GPUs, and `cpu` | every GPU in `nvidia-smi` order, then `cpu` |
| `ROUTER_STABLE_SECONDS` | how long a GPU must be free before it is used | `15` |
| `ROUTER_BUSY_PERCENT` | load of other programs that makes a GPU busy | `20` |
| `ROUTER_SPREAD` | run parallel requests on different GPUs | `true` |
| `ROUTER_IDLE_MOVE` | move idle models to a higher GPU once it is free | `true` |
| `ROUTER_MOE_FIT` | share of a mixture-of-experts model a GPU must hold. Below 1 for a llama.cpp with the MoE cache (`LLAMA_ARG_MOE_CACHE_FIT=1`), which keeps the busiest experts on the GPU | `1` |
| `ROUTER_MIN_FIT` | share of a model a GPU must hold to run it partly on the CPU | `0.5` |
| `ROUTER_MARGIN_MB` | memory needed on top of the model file (context). Once a model was on a GPU in full, the size it really took counts instead of its file (kept in `.router-sizes.json` next to the models) | `1024` |
| `ROUTER_BASE_PORT` | first internal port (one per route, inside the container) | `11500` |

All normal Ollama variables (`OLLAMA_KEEP_ALIVE`, `OLLAMA_FLASH_ATTENTION`,
`OLLAMA_KV_CACHE_TYPE`…) work as usual and apply to every route.

## Details

- Inside the container the router starts one `ollama serve` per route, each
  seeing only its own GPU (or no GPU for `cpu`). All share the model folder.
- `/api/chat` and `/api/generate` can move mid-answer. They do not move while
  the model is still thinking or after it wrote a tool call, and never for
  requests with `format`, `raw`, `suffix`, `context` or `template`. After a move
  `eval_count` counts the tokens of both parts.
- Requests with `options.num_gpu: 0` stay on the CPU route.
- A request can pick its route with the header `X-Ollama-Route`: a GPU UUID,
  an option number (`2`), `gpu <nvidia-smi index>` or `cpu` (`auto` or no
  header = the router picks). It then runs there only and is not moved, and the
  idle mover leaves that model alone for 30 minutes. A name that matches no
  route gives a 400. Handy for benchmarks that compare GPUs; `GET
  /router/status` lists the routes with their UUIDs.
- The OpenAI endpoints (`/v1/...`) and embeddings pick a route at the start.
- `/api/ps` lists the loaded models of every route. Pull, delete and the other
  endpoints go to option 1.
- `GET /router/net` lists the container's open connections to addresses
  outside your LAN, Docker and VPN ranges, plus how many downloads (`pulls`)
  run right now. A privacy check can read it while a model answers: a model
  file alone never opens a connection, so anything there besides a download
  is worth a look.

```json
{"readable": true, "outside": [], "pulls": 0}
```
- `docker logs` shows each decision:

```
/api/chat qwen3.5:4b -> option 2 GPU 1 (NVIDIA GeForce GTX 1650) (1: 2863 MB free, model needs 4511 MB)
/api/chat qwen3.5:4b: option 1 GPU 0 (Tesla T4) became free, moving there from option 2 after 202 tokens
```

## Build it yourself

```sh
docker build -t ollama-gpu-router .
```
