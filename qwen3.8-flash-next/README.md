# Qwen3.8-Flash-Next on a single 24 GB card (RTX 3090 / 3090 Ti)

Qwen3.8-Flash-Next — a 125B Mixture-of-Experts with 24,576 experts and 10
active per token — at **full 262,144-token context**, with **vision**, on
1x3090 or 3090 Ti (24 GB), in Docker. The weights are 84.5 GB, so they do not
fit in 24 GB: the hot experts sit on the card and the rest stream from system
RAM. Engine is **Strata 0.2.23** — the upstream release, pinned, no patches.

This is the modest version of that idea: nine environment variables, one
compose file, no tuning pass, no drafter. It is a normal, daily-usable setup —
the same card, the same port, the same OpenAI-compatible API as the
[27B recipe](../qwen3.8-27b/), just spending RAM instead of VRAM.

## TL;DR

| | |
|---|---|
| Model | Qwen3.8-Flash-Next — IQ3_S (GSQ-RCO, ISTA-DASLab), 2 shards + vision projector |
| Size on disk | 84.5 GB of GGUFs (83.6 GB of shards + 0.9 GB projector) |
| Engine | Strata `0.2.23-cuda13` (Docker, pinned) — upstream release, no patches |
| Context | 262,144 tokens |
| KV cache | `k8v4` — 8-bit keys / 4-bit values (~6.0 GB at 262k) |
| Parallel requests | 1 |
| Vision | on, GPU reader (~1.4 GB reserved) |
| Drafter | off |
| VRAM | ~23.5 GB of 24.5 GB |
| RAM | ~52 GB of 62 GB — the experts live here |
| Power | card default (450 W on the Ti, 350 W on the 3090) — not swept |
| Speed (measured) | 4,052 tok/s prefill at ~30k tokens; 5.46–13.13 s end-to-end on a fixed coding prompt, by thinking level |
| API | OpenAI-compatible on port 8091, bearer key required |

## Why IQ3_S

The IQ3_S GSQ-RCO build is the size the model's maintainers say matches the
full model on their published tests. It is what I run: ~3.5 bits per weight,
which is why the 125B of parameters land in 54.8 GB.

Smaller builds exist (Q2_0, IQ2_XS, IQ3_XXS) and would leave more RAM and disk
free, but for a 3090 the maintainers only publish *estimates* for those — IQ3_S
is the smallest build backed by real numbers. Bigger builds (Q4_K_XL and up)
are 100+ GB and change the RAM story from "tight" to "no".

## Where the weights actually live

The one-card trick is not a magic kernel — it is memory placement:

| Piece | Size | Lives in |
|---|---|---|
| Hot experts + attention | ~23.5 GB | **VRAM** (the card keeps what it can) |
| All 24,576 experts | ~50 GB | **system RAM**, streamed per token (the VRAM copy is a subset of this) |
| Lookup table (shard 2) | 28.8 GB | **SSD**, random-read per token |

So the budget is ~23.5 GB VRAM **and** ~50 GB RAM **and** 84.5 GB of disk. On a
62 GB box that leaves ~10 GB for the OS, and it is the RAM that is tight, not
the card. A fast SSD matters: shard 2 is read per token.

## Why Strata

The obvious alternative is llama.cpp, but club-3090's composes for this model
are dual-, 4- and 8-card builds — there is no single-card composition. Strata
is the engine written for exactly this shape: one card plus system RAM, hot
experts in VRAM, the rest in RAM, the lookup table on the SSD. It is a stock
release — `ghcr.io/niko1221/strata:0.2.23-cuda13`, no patched layers, no custom
build.

## Quick start

Requirements: a 24 GB RTX 3090 / 3090 Ti, Docker with the NVIDIA Container
Toolkit, ~62 GB of RAM, ~90 GB of free disk on a fast SSD.

### 1. Get the model

```bash
cd qwen3.8-flash-next
./scripts/fetch.sh            # 84.5 GB, resumable — re-run to continue
```

It lands flat in `models/` (the HF repo keeps the shards in an `IQ3_S/`
subfolder; the script flattens them so Strata sees all three files). Throttle
with `RATE=2M ./scripts/fetch.sh`; put it elsewhere with `DIR=/mnt/ssd/models`.

### 2. Set an API key

```bash
echo "API_KEY=$(openssl rand -hex 24)" > .env
```

The compose file refuses to start without one — the endpoint is bearer-key
protected.

### 3. Start

```bash
./scripts/start.sh
```

It preflights VRAM and RAM (and offers to stop a desktop session holding
~530 MiB of VRAM), runs `docker compose up`, and waits for
`http://localhost:8091/v1/models`.

**The first start is the long one** — it builds a prepared pack into the
`strata-data` volume and pulls the engine package. Later starts load the pack
in ~45–60 s. If yours is slow, `TIMEOUT=7200 ./scripts/start.sh`.

### 4. Talk to it

```bash
KEY=$(grep API_KEY .env | cut -d= -f2)
curl -s localhost:8091/v1/models -H "Authorization: Bearer $KEY"
curl -s localhost:8091/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KEY" -d '{
  "model": "qwen3.8-flash-next-iq3_s",
  "messages": [{"role": "user", "content": "Say hi in exactly three words."}]
}'
```

Vision is on (`text` + `image` in `/v1/models`): send an `image_url` content
part. Inside the container, `strata connect pi` prints the exact client
settings.

### 5. Stop

```bash
./scripts/stop.sh                     # compose down + GPU/RAM state report
./scripts/stop.sh --free-desktop      # also stop gdm to reclaim ~530 MiB of VRAM
```

The prepared pack and the engine package stay in their volumes, so the next
start is the fast one. `restart: "no"` is deliberate: this container wants
~50 GB of RAM, so it gets started on purpose, not on boot.

## Every setting, and why

| Setting | Value | Why |
|---|---|---|
| `FAMILY` / `MODEL` | `qwen` / `iq3_s` | Selects the engine package and the build to load |
| `MODEL_PATH` | `/models` | The mounted folder with both shards + projector |
| `CONTEXT` | `256k` | 262,144 tokens, Strata's spelling |
| `KV` | `k8v4` | 8-bit keys / 4-bit values: ~6.0 GB at 262k; plain int8 would be ~7.9 GB |
| `PARALLEL` | `1` | Each extra slot takes its own KV slice; the 262k pool leaves no room |
| `VISION` | `gpu` | Image encoder on the card (~1.4 GB reserved) |
| `DRAFTING` | `off` | No speculative drafter layer: a ~6 GB download, and the MoE is already fast |
| `TUNE` | `skip` | Skip the first-start tuning pass |
| `API_KEY` | your key | Bearer auth on the endpoint; required |
| `stop_grace_period` | `2m` | Unloading ~50 GB of weights takes a while |

## Measured

Single 3090 Ti, this exact compose, 262,144 ctx, 2026-11:

| Test | Result |
|---|---|
| Prefill, ~30k-token prompt | **4,052 tok/s** |
| Fixed coding prompt, thinking off | 5.46 s end to end |
| Fixed coding prompt, thinking low | 7.90 s |
| Fixed coding prompt, thinking medium | 12.70 s |
| Fixed coding prompt, thinking high | 13.13 s |
| Load from the prepared pack | ~45–60 s |
| `/v1/models` reports | `context_length` 262,144, modalities text + image |

The wall-clock rows include the model's thinking tokens, so they are the honest
agent-facing number: what a request costs at each thinking level. Decode tok/s
was not measured separately on this build.

## Ops notes

**Port 8091 is shared with the 27B recipe.** Both recipes default to it; run
one at a time, or set `PORT=8092` for the second.

**RAM is the binding constraint.** ~52 GB in use of 62 GB. If the box starts
swapping, decode collapses — close the browser before blaming the model. RAM
usage is checked at start; `FORCE=1` overrides the abort.

**No power cap.** This recipe runs at the card default (450 W on the Ti). The
350 W knee in [the 27B recipe](../qwen3.8-27b/) was measured on the 27B
workload; this model streams from RAM and was never swept. `POWER_LIMIT=<watts>
./scripts/start.sh` applies one if you want to try.

**Thinking levels.** The API takes `reasoning_effort` (`none` / `low` /
`medium` / `high`); Strata maps the names to the model's trained numeric
levels. If your client has its own "off", map it to `none` — otherwise the
client's *off* silently becomes Strata's default `low`.

## Caveats

- **IQ3_S is a ~3.5 bpw quant.** The maintainers report full-model parity on
  their published tests; that is their claim, not a measurement of mine. If
  quality matters more than RAM headroom, step up and re-check the fit.
- **The drive is part of the recipe.** Shard 2 is random-read per token. A
  DRAM-less QLC drive shared with the OS will land below the published numbers;
  a plain NVMe with DRAM will do better.
- **The speed numbers are one card, one prompt set.** The prefill figure is a
  single ~30k-token run; the four timings are one fixed coding task. Treat them
  as a shape, not a benchmark suite.
- **RAM headroom is thin.** 62 GB is enough for the model plus a light session;
  it is not enough for the model plus a browser with 40 tabs. Nothing here
  fixes that except more RAM.
