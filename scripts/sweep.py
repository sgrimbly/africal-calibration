#!/usr/bin/env python3
"""Sweep the full task x language x arm grid for one model, loading the vLLM engine once.

Run on a GPU node. Cells whose output JSONL already exists are skipped, so the job can be
resumed. The first cell actually run acts as a smoke gate: if its parse rate is below
--min-parse-rate the job stops before running the rest of the grid.

  python -m scripts.sweep --model CohereLabs/aya-expanse-8b --dtype bfloat16 --out-dir results \
      --n-rotations 4
"""
from __future__ import annotations

import argparse
import os
import sys

from africal.languages import LANGS

# Samples per item for the self_consistency arm.
N_SAMPLES = 10


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF repo id of the model to sweep")
    ap.add_argument("--name", default=None, help="output basename (default: model basename)")
    ap.add_argument("--tasks", default="afrimmlu,afrixnli")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--arms", default="token_prob,verbalised")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quantization", default=None, help="fp8 | awq | gptq | ... (online or checkpoint)")
    ap.add_argument("--revision", default=None, help="Hub commit of the model (default: latest)")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--n-rotations", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="cap items per cell (debug only)")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--min-parse-rate", type=float, default=0.5,
                    help="abort if the first cell run parses below this rate")
    ap.add_argument("--force", action="store_true", help="re-run cells whose output exists")
    args = ap.parse_args()

    # Import after argparse so --help works without vLLM installed.
    from vllm import LLM
    from africal.run_vllm import run, _llm_kwargs

    name = args.name or args.model.rsplit("/", 1)[-1]
    tasks = [t for t in args.tasks.split(",") if t]
    langs = [lang for lang in args.langs.split(",") if lang]
    arms = [a for a in args.arms.split(",") if a]
    os.makedirs(args.out_dir, exist_ok=True)

    cells = [(t, lang, a) for t in tasks for lang in langs for a in arms]
    print(f"[sweep] model={args.model} name={name}  grid={len(cells)} cells "
          f"({len(tasks)} tasks x {len(langs)} langs x {len(arms)} arms), n_rotations={args.n_rotations}",
          flush=True)

    print(f"[sweep] building engine once (quantization={args.quantization}, dtype={args.dtype}, "
          f"gpus={args.gpus})...", flush=True)
    llm = LLM(**_llm_kwargs(args.model, args.dtype, args.gpus, args.max_model_len,
                             args.quantization, args.revision))

    done = skipped = 0
    first_run = True
    for i, (task, lang, arm) in enumerate(cells, 1):
        out = os.path.join(args.out_dir, f"{name}-{task}-{lang}-{arm}-en.jsonl")
        if os.path.exists(out) and os.path.getsize(out) > 0 and not args.force:
            skipped += 1
            continue
        print(f"[sweep] ({i}/{len(cells)}) {task}/{lang}/{arm} -> {out}", flush=True)
        parse_rate = run(args.model, task, lang, arm, "en",
                         n_samples=N_SAMPLES, dtype=args.dtype, gpus=args.gpus,
                         limit=args.limit, out_path=out,
                         n_rotations=args.n_rotations, max_model_len=args.max_model_len,
                         quantization=args.quantization, sample=args.sample, llm=llm)
        if first_run:
            first_run = False
            if parse_rate < args.min_parse_rate:
                print(f"[sweep] first cell parse_rate={parse_rate:.3f} < {args.min_parse_rate}; "
                      "stopping.", flush=True)
                return 1
            print(f"[sweep] first cell parse_rate={parse_rate:.3f}; running the rest.", flush=True)
        done += 1

    print(f"[sweep] done name={name}  ran={done} skipped={skipped} (of {len(cells)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
