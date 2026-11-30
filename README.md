# simply_3090

Running local LLMs on a single 3090 / 3090 Ti (24 GB),
stock upstream engines (llama.cpp, plus Strata for the one model that streams
its experts from RAM), Docker. No custom engine patches. Each subfolder is one
working setup, fully documented: what it is, why each flag exists, measured
numbers, and scripts you can actually run on your own box.

## Setups

| Folder | What it runs | Highlights |
|---|---|---|
| [`qwen3.8-27b/`](qwen3.8-27b/) | Qwen3.8-27B (Q4_K_XL) + vision, **262k context**, vision offloaded to CPU, built-in MTP drafter | my go-to local coding setup (pi agent) — full 256k context on 24 GB; energy-optimised 350 W power cap with the measured underclock sweep behind it |
| [`qwen3.8-flash-next/`](qwen3.8-flash-next/) | Qwen3.8-Flash-Next IQ3_S — 125B MoE, 10 active experts/token — + vision, **262k context** | a 125B MoE on one card: 84.5 GB of weights, hot experts in ~23.5 GB VRAM, the rest streamed from ~52 GB RAM; Strata 0.2.23, nine settings, no tuning |

Both recipes default to port 8091 — run one at a time, or set `PORT` for the
second.

## qwen3.8-27b at a glance

**Speed** — 3090 Ti @ 350 W cap, this exact setup:

| Workload | tok/s |
|---|---|
| Decode, short prompt (MTP drafter n=2, 76% acceptance) | 77.6 |
| Decode, ~20k-token context | 66.0 |
| Prefill, ~20k-token context | 1,185 |

![Qwen3.8-27B GGUF quant ladder — top-1% accuracy vs quant size by provider; the running quant UD-Q4_K_XL is circled](qwen3.8-27b/media/quant-ladder-q4kxl.png)

*The circled **UD-Q4_K_XL** is the highest quant that still runs at full 262k
context on 24 GB — the prod-grade pick for daily coding.*

![Underclock sweep 250–400 W: energy cost and speed vs measured GPU power; knee ≈ 350 W](qwen3.8-27b/media/energy_speed_full.png)

*350 W keeps ~91% of prefill and ~78% of long-context decode speed at ~80% of
the 450 W power.*

## qwen3.8-flash-next at a glance

**What it is** — Qwen3.8-Flash-Next, a 125B MoE: 24,576 experts, 10 active per
token. It does **not** fit in 24 GB — the hot experts sit on the card, ~50 GB of
experts stream from system RAM, and the 28.8 GB lookup table stays on the SSD.
IQ3_S quant, 84.5 GB on disk, engine Strata 0.2.23 (stock release).

**Speed** — 3090 Ti @ 450 W card default, this exact setup:

| Workload | tok/s |
|---|---|
| Prefill, 23k-token prompt (cold) | 3,426 |
| Prefill, 189k-token prompt (cold) | 3,423 |
| Decode, 3k / 23k / 189k context | 65–83 |
| Repeat of the same prompt (prefix cache) | 0.1 s to first token |

**Memory** — 23.5 GB VRAM of 24.5 · 55 GB RAM of 62 · 84.5 GB of disk.

**Time per request** — one fixed coding prompt: 15.3 s at thinking off (1,207
output tokens), 48.8 s at thinking high (3,956).

*Both curves are flat with depth* — prefill holds ~3,400 tok/s and decode
65–83 tok/s from 3k to 189k tokens, unlike the dense 27B above, which drops
from 70.8 to 33.2 tok/s decode over the same range. That is the 10 active
experts per token: cost per token does not grow with context. Raw rows:
[`qwen3.8-flash-next/bench/2026-11-30.json`](qwen3.8-flash-next/bench/2026-11-30.json).

Every setup folder is self-contained:

```
<setup>/
├── README.md    # the write-up
├── compose/     # docker compose (annotated with the measured boot record)
├── scripts/     # start / stop / fetch / power-limit / bench (run on the GPU box)
├── bench/       # raw measurement rows, when the numbers are measured
└── media/       # charts
```
