#!/usr/bin/env python3
"""Bench Qwen3.8-Flash-Next (Strata) on one 24 GB card.

Strata has no llama.cpp-style `timings` object and no /tokenize, so this uses
the OpenAI surface only: streaming TTFT for prefill, usage/chunk count for
decode, and nvidia-smi sampling for GPU power.

Measures:
  A. prefill + decode at ~3k and ~23k prompt tokens (2 reps, unique prefix each)
  B. four thinking levels end-to-end on a fixed coding prompt
  C. one vision request (image_url, base64)
  D. one needle-in-a-haystack at ~240k tokens
  E. GPU power/VRAM sampled throughout

Usage (on the GPU box, with the server up):
    BENCH_KEY=$(grep API_KEY .env | cut -d= -f2) ./scripts/bench.py

Env: BENCH_BASE (default http://127.0.0.1:8091/v1), BENCH_KEY, BENCH_MODEL,
     BENCH_OUT (default ../bench/latest.json), BENCH_IMAGE, SKIP_LONG=1,
     SKIP_VISION=1
"""
import base64
import json
import os
import random
import string
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("BENCH_BASE", "http://127.0.0.1:8091/v1")
KEY = os.environ.get("BENCH_KEY", "")
MODEL = os.environ.get("BENCH_MODEL", "qwen3.8-flash-next-iq3_s")
OUT = os.environ.get("BENCH_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "latest.json"))
SKIP_LONG = os.environ.get("SKIP_LONG", "0") == "1"
SKIP_VISION = os.environ.get("SKIP_VISION", "0") == "1"
IMAGE = os.environ.get("BENCH_IMAGE", "/usr/share/pixmaps/debian-logo.png")

RESULTS = []


def log(msg):
    print(msg, flush=True)


def _req(path, obj, timeout=1800):
    data = json.dumps(obj).encode()
    r = urllib.request.Request(BASE + path, data=data, method="POST")
    r.add_header("Content-Type", "application/json")
    if KEY:
        r.add_header("Authorization", "Bearer " + KEY)
    return urllib.request.urlopen(r, timeout=timeout)


def chat(obj, timeout=1800):
    """Non-streaming request. Returns (elapsed, json, headers)."""
    t0 = time.time()
    with _req("/chat/completions", obj, timeout) as resp:
        body = json.loads(resp.read())
    return time.time() - t0, body


def chat_stream(obj, timeout=1800):
    """Streaming request. Returns dict with ttft, total, chunks, usage, text."""
    obj = dict(obj)
    obj["stream"] = True
    obj.setdefault("stream_options", {"include_usage": True})
    t0 = time.time()
    first = None
    last = None
    chunks = 0
    text = []
    usage = None
    fin = None
    with _req("/chat/completions", obj, timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                if piece:
                    now = time.time()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
                    text.append(piece)
                if ch.get("finish_reason"):
                    fin = ch["finish_reason"]
    end = time.time()
    if first is None:
        first = end
    return {
        "ttft": first - t0,
        "total": end - t0,
        "decode_span": end - first,
        "chunks": chunks,
        "usage": usage,
        "finish": fin,
        "text": "".join(text),
    }


class Power:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                if out:
                    p, u, m = [x.strip() for x in out[0].split(",")]
                    self.samples.append((time.time(), float(p), float(u), float(m)))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join(timeout=3)

    def window(self, t0, t1):
        pts = [s for s in self.samples if t0 <= s[0] <= t1]
        if not pts:
            return {}
        pw = [s[1] for s in pts]
        return {"avgW": sum(pw) / len(pw), "maxW": max(pw), "n": len(pts),
                "vram": max(s[3] for s in pts)}


def _read_big_text():
    for p in ("/usr/share/common-licenses/GPL-3", "/usr/share/common-licenses/GPL-2",
              "/usr/share/common-licenses/Apache-2.0", "/usr/share/dict/words"):
        try:
            with open(p, "r", errors="replace") as f:
                t = f.read()
            if len(t) > 20000:
                return t
        except OSError:
            continue
    raise SystemExit("no source text found on this box")


def build_prompt(target_tokens, needle=None):
    """Roughly target_tokens tokens of real text, unique prefix, optional needle."""
    src = _read_big_text()
    head = "session " + "".join(random.choices(string.ascii_lowercase + string.digits, k=12)) + "\n"
    need = int(target_tokens * 3.6)
    body = []
    n = len(head)
    i = 0
    while n < need:
        chunk = src[i % len(src):]
        body.append(chunk)
        n += len(chunk)
        i += 1
        if i > 400:
            break
    text = head + "".join(body)[:need]
    if needle:
        mid = len(text) // 2
        text = text[:mid] + f"\n{needle}\n" + text[mid:]
    return text


def probe():
    """Capability probe: usage in stream? reasoning_effort accepted?"""
    small = {"model": MODEL, "messages": [{"role": "user", "content": "Say hi."}],
             "max_tokens": 32}
    r = chat_stream(small)
    log(f"  stream: ttft={r['ttft']:.2f}s chunks={r['chunks']} usage={r['usage']}")
    usage_ok = bool(r["usage"])
    effort_ok = True
    try:
        e, b = chat({"model": MODEL, "messages": [{"role": "user", "content": "Say hi."}],
                     "max_tokens": 32, "reasoning_effort": "none"})
        log(f"  reasoning_effort accepted: {e:.2f}s, usage={b.get('usage')}")
    except urllib.error.HTTPError as ex:
        effort_ok = False
        log(f"  reasoning_effort REJECTED: {ex.code} {ex.read()[:200]!r}")
    return usage_ok, effort_ok


def run_depth(power, target_tokens, reps=2):
    for rep in range(1, reps + 1):
        prompt = build_prompt(target_tokens)
        body = {"model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 128, "temperature": 0.7, "reasoning_effort": "none"}
        t0 = time.time()
        r = chat_stream(body)
        t1 = time.time()
        u = r["usage"] or {}
        pt = u.get("prompt_tokens")
        ct = u.get("completion_tokens") or r["chunks"]
        row = {
            "test": f"depth_{target_tokens}",
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "rep": rep,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "ttft_s": round(r["ttft"], 3),
            "total_s": round(r["total"], 3),
            "decode_span_s": round(r["decode_span"], 3),
            "prefill_tps": round(pt / r["ttft"], 1) if pt and r["ttft"] > 0 else None,
            "decode_tps": round((ct - 1) / r["decode_span"], 1) if ct and ct > 1 and r["decode_span"] > 0 else None,
            "finish": r["finish"],
        }
        row.update({k: round(v, 1) if isinstance(v, float) else v
                    for k, v in power.window(t0, t1).items()})
        RESULTS.append(row)
        log(f"  depth {target_tokens} rep{rep}: prompt={pt} tok  ttft={row['ttft_s']}s "
            f"prefill={row['prefill_tps']} tok/s  decode={row['decode_tps']} tok/s "
            f"({ct} tok in {row['decode_span_s']}s, {row.get('avgW')} W)")


def run_cache(power, target_tokens=30000):
    """Same prompt twice: does the engine cache the prefix?"""
    prompt = build_prompt(target_tokens)
    for rep in (1, 2):
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 32, "temperature": 0.7, "reasoning_effort": "none"}
        t0 = time.time()
        r = chat_stream(body)
        u = r["usage"] or {}
        row = {"test": "prefix_cache", "rep": rep, "prompt_tokens": u.get("prompt_tokens"),
               "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "ttft_s": round(r["ttft"], 3), "total_s": round(r["total"], 3)}
        row.update({k: round(v, 1) if isinstance(v, float) else v
                    for k, v in power.window(t0, time.time()).items()})
        RESULTS.append(row)
        log(f"  cache rep{rep}: prompt={row['prompt_tokens']} cached={row['cached_tokens']} "
            f"ttft={row['ttft_s']}s")


def run_levels(power, effort_ok):
    prompt = ("Write a Python function that parses a PGN chess file into a list of "
              "moves, with a short docstring and three unit tests. Reply with code only.")
    for level in ["none", "low", "medium", "high"]:
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 4096, "temperature": 0.7}
        if effort_ok:
            body["reasoning_effort"] = level
        t0 = time.time()
        try:
            el, b = chat(body)
        except urllib.error.HTTPError as ex:
            log(f"  level {level}: HTTP {ex.code} {ex.read()[:200]!r}")
            continue
        u = b.get("usage") or {}
        det = u.get("completion_tokens_details") or {}
        row = {
            "test": "thinking_level",
            "level": level,
            "wall_s": round(el, 2),
            "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": det.get("reasoning_tokens"),
            "finish": (b.get("choices") or [{}])[0].get("finish_reason"),
            "chars": len(((b.get("choices") or [{}])[0].get("message") or {}).get("content") or ""),
        }
        row.update({k: round(v, 1) if isinstance(v, float) else v
                    for k, v in power.window(t0, time.time()).items()})
        RESULTS.append(row)
        log(f"  level {level:6s}: {row['wall_s']:6.2f}s  out={row['completion_tokens']} tok"
            f"  reasoning={row['reasoning_tokens']}  {row.get('avgW')} W")


def run_vision(power):
    try:
        with open(IMAGE, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
    except OSError as ex:
        log(f"  vision skipped: {ex}")
        return
    body = {"model": MODEL, "max_tokens": 200, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe this image in one sentence."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]}
    t0 = time.time()
    try:
        r = chat_stream(body)
    except urllib.error.HTTPError as ex:
        log(f"  vision FAILED: HTTP {ex.code} {ex.read()[:300]!r}")
        return
    row = {"test": "vision", "image": IMAGE, "ttft_s": round(r["ttft"], 3),
           "total_s": round(r["total"], 3), "chunks": r["chunks"],
           "answer": r["text"][:200]}
    row.update({k: round(v, 1) if isinstance(v, float) else v
                for k, v in power.window(t0, time.time()).items()})
    RESULTS.append(row)
    log(f"  vision: ttft={row['ttft_s']}s total={row['total_s']}s -> {row['answer'][:120]!r}")


def run_long(power, target_tokens=240000):
    needle = "The secret verification code is 7F3A-91KD. Remember it."
    prompt = build_prompt(target_tokens, needle=needle)
    body = {"model": MODEL, "reasoning_effort": "none", "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt + "\n\nQuestion: what is the secret verification code? Reply with the code only."}]}
    t0 = time.time()
    try:
        r = chat_stream(body)
    except urllib.error.HTTPError as ex:
        log(f"  long-context FAILED: HTTP {ex.code} {ex.read()[:300]!r}")
        return
    u = r["usage"] or {}
    pt = u.get("prompt_tokens")
    found = "7F3A-91KD" in r["text"].upper()
    row = {"test": "needle_240k", "prompt_tokens": pt, "ttft_s": round(r["ttft"], 3),
           "total_s": round(r["total"], 3), "found": found, "answer": r["text"][:200],
           "prefill_tps": round(pt / r["ttft"], 1) if pt and r["ttft"] > 0 else None}
    row.update({k: round(v, 1) if isinstance(v, float) else v
                for k, v in power.window(t0, time.time()).items()})
    RESULTS.append(row)
    log(f"  needle 240k: prompt={pt} tok  ttft={row['ttft_s']}s  prefill={row['prefill_tps']} tok/s"
        f"  FOUND={found}  answer={row['answer'][:80]!r}")


def main():
    log(f"== bench {MODEL} @ {BASE}  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,power.limit,memory.used,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.strip().splitlines()[1]
    log(f"  GPU: {smi}")
    log(f"  RAM: {mem}")
    usage_ok, effort_ok = probe()
    power = Power().start()
    try:
        log("== A. prefill/decode by depth")
        run_depth(power, 4000)
        run_depth(power, 30000)
        log("== A2. prefix cache (same prompt twice)")
        run_cache(power)
        log("== B. thinking levels")
        run_levels(power, effort_ok)
        if not SKIP_VISION:
            log("== C. vision")
            run_vision(power)
        if not SKIP_LONG:
            log("== D. needle at 240k")
            run_long(power)
    finally:
        power.stop()
    smi2 = subprocess.run(["nvidia-smi", "--query-gpu=name,power.limit,memory.used,memory.total",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    mem2 = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.strip().splitlines()[1]
    log(f"  after: GPU {smi2}")
    log(f"  after: RAM {mem2}")
    with open(OUT, "w") as f:
        json.dump({"model": MODEL, "base": BASE, "usage_in_stream": usage_ok,
                   "reasoning_effort": effort_ok, "gpu_before": smi, "gpu_after": smi2,
                   "ram_before": mem, "ram_after": mem2, "rows": RESULTS}, f, indent=2)
    log(f"== wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
