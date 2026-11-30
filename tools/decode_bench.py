#!/usr/bin/env python3
"""Repeatable long-context decode request for the Strata V100 path.

This is a throughput smoke/measurement tool, not a quality benchmark.  It uses
real Strata source as context and reports the server's token accounting plus
wall time without printing the API key or generated text.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path


DEFAULT_FILES = (
    "engine/src/core/verify.cpp",
    "engine/src/core/mtp.cpp",
    "engine/src/kernels/cuda/verify_kernels.cu",
    "engine/src/kernels/cuda/elementwise.cu",
)


def corpus(root: Path, target_chars: int) -> str:
    parts = []
    for name in DEFAULT_FILES:
        text = (root / name).read_text(encoding="utf-8", errors="replace")
        parts.append(f"\n===== {name} =====\n{text}\n")
    seed = "".join(parts)
    if not seed:
        raise SystemExit("empty source corpus")
    repeated = (seed * ((target_chars // len(seed)) + 1))[:target_chars]
    return (
        "You are reviewing a Strata CUDA implementation. The following source corpus is intentionally long. "
        "Answer the final question using only the supplied code and identify the relevant function names.\n\n"
        + repeated
        + "\n\nQUESTION: Explain, in concise numbered points, how the verification path coordinates mapped-memory flags, "
        "captured CUDA graphs, and CPU expert work. Mention two likely sources of GPU idle gaps."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("STRATA_URL", "http://10.60.30.37:8080"))
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY"))
    ap.add_argument("--model", default=os.environ.get("STRATA_MODEL", "qwen3.8-flash-next-iq3_s-volta-262k-split26-spec3-pf16k-mtp16k"))
    ap.add_argument("--target-tokens", type=int, choices=(100000, 200000), required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    if not args.api_key:
        raise SystemExit("set STRATA_API_KEY or pass --api-key")

    # Qwen code averages roughly 3-4 characters/token; actual usage is reported by the server.
    prompt = corpus(args.source_root, args.target_tokens * 3)
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + args.api_key},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as response:
        result = json.loads(response.read())
    elapsed = time.monotonic() - started
    print(json.dumps({
        "target_tokens": args.target_tokens,
        "usage": result.get("usage"),
        "finish_reason": result.get("choices", [{}])[0].get("finish_reason"),
        "wall_seconds": round(elapsed, 3),
        "model": args.model,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
