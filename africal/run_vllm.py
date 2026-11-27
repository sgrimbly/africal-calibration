"""Offline vLLM runner: one (model, task, language, arm) cell -> JSONL of per-item
prediction, confidence and correctness, plus a <out>.meta.json run manifest.

Arms: token_prob | verbalised | self_consistency. Examples:
    python -m africal.run_vllm --task afrimmlu --lang swa --inspect
    python -m africal.run_vllm --model CohereForAI/aya-expanse-8b --task afrimmlu --lang swa \
        --arm token_prob --dtype bfloat16

Output goes to results/<model>-<task>-<lang>-<arm>-<instruction language>.jsonl by default,
as the sweep script writes it.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np

from africal.prompts import (
    build_mcq_prompt,
    option_logprob_confidence,
    parse_letter,
    parse_verbalised,
    self_consistency_confidence,
    strip_thinking,
)

# (hf_repo, subset) per task.
TASK_SOURCE = {
    "afrimmlu": ("masakhane/afrimmlu", None),
    "afrixnli": ("masakhane/afrixnli", None),
    "uhura_arc": ("masakhane/uhura-arc-easy", None),
    "uhura_truthfulqa": ("masakhane/uhura-truthfulqa", None),
    # Belebele: FLORES-200 passage reading comprehension, 4-option MCQ, 900 items/lang,
    # 'test' split only; not translated from MMLU. Configs are FLORES codes (BELEBELE_LANG).
    "belebele": ("facebook/belebele", None),
    # Global-MMLU: human/MT-translated MMLU, 4-option MCQ, ~14k items/lang, with a
    # cultural_sensitivity_label (CS/CA). Configs are 2-letter codes (GLOBAL_MMLU_LANG).
    "global_mmlu": ("CohereLabs/Global-MMLU", None),
    # English MMLU reproduction check. Pass --lang all.
    "mmlu_en": ("cais/mmlu", None),
}
LETTERS = "ABCDEFGH"

# AfriXNLI is presented as a 3-option MCQ so the rotation/logprob/parsing code is reused.
# Option order must match the integer labels (XNLI: 0=entailment, 1=neutral, 2=contradiction).
NLI_OPTIONS = ["Entailment", "Neutral", "Contradiction"]

# Uhura configs are '<code>_multiple_choice' with short codes, not ISO-639-3, and only these
# languages exist. nso (Northern Sotho) is Uhura-only and distinct from our sot.
UHURA_LANG = {"eng": "en", "swa": "sw", "hau": "ha", "yor": "yo",
              "zul": "zu", "amh": "am", "nso": "nso"}

# Belebele configs are FLORES-200 codes. Twi and Ewe are not in Belebele; Oromo is West
# Central Oromo (gaz_Latn) and Swahili is swh_Latn.
BELEBELE_LANG = {
    "eng": "eng_Latn", "swa": "swh_Latn", "hau": "hau_Latn", "yor": "yor_Latn",
    "amh": "amh_Ethi", "zul": "zul_Latn", "xho": "xho_Latn", "ibo": "ibo_Latn",
    "sna": "sna_Latn", "kin": "kin_Latn", "sot": "sot_Latn", "lug": "lug_Latn",
    "lin": "lin_Latn", "wol": "wol_Latn", "orm": "gaz_Latn",
}

# Global-MMLU covers English and 6 of our African languages. Swahili and Yoruba are human
# translations; amh/hau/ibo/sna are machine-translated.
GLOBAL_MMLU_LANG = {"eng": "en", "swa": "sw", "hau": "ha", "yor": "yo",
                    "amh": "am", "ibo": "ig", "sna": "sn"}


def load_raw(task, lang, split="test"):
    from datasets import load_dataset

    repo, subset = TASK_SOURCE[task]
    if task in ("uhura_arc", "uhura_truthfulqa"):
        config = f"{UHURA_LANG.get(lang, lang)}_multiple_choice"
    elif task == "belebele":
        config = BELEBELE_LANG.get(lang, lang)
    elif task == "global_mmlu":
        config = GLOBAL_MMLU_LANG.get(lang, lang)
    elif subset:
        config = f"{subset}_{lang}"
    else:
        config = lang
    return load_dataset(repo, config, split=split)


# Optional per-item columns copied to the output row under "meta" when present, so analysis
# can subset without re-reading the dataset.
META_KEYS = ("cultural_sensitivity_label", "subject_category", "subject")


def normalise_row(row):
    """Map a raw dataset row to {question, options, answer_idx[, meta]}."""
    out = _normalise_fields(row)
    meta = {k: row[k] for k in META_KEYS if k in row}
    if meta:
        out["meta"] = meta
    return out


def _normalise_fields(row):
    # Belebele: flores_passage + question + mc_answer1..4 + correct_answer_num ("1".."4").
    # Passage goes into the question field so the rotation/logprob machinery is unchanged.
    if "flores_passage" in row and "mc_answer1" in row:
        opts = [row[f"mc_answer{i}"] for i in (1, 2, 3, 4)]
        q = f"Passage: {row['flores_passage']}\n\nQuestion: {row['question']}"
        return {"question": q, "options": opts, "answer_idx": int(row["correct_answer_num"]) - 1}
    # AfriXNLI: premise + hypothesis + integer label -> 3-way relation MCQ.
    if "premise" in row and "hypothesis" in row and "options" not in row and "choices" not in row:
        q = (f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\n\n"
             "What is the relationship between the premise and the hypothesis?")
        return {"question": q, "options": list(NLI_OPTIONS), "answer_idx": int(row["label"])}
    # Uhura ARC-easy: choices = {"label": [...], "text": [...]}, answerKey is a letter.
    if isinstance(row.get("choices"), dict) and "text" in row["choices"]:
        ch = row["choices"]
        options = list(ch["text"])
        labels = list(ch.get("label") or LETTERS[: len(options)])
        key = row.get("answerKey")
        answer_idx = labels.index(key) if key in labels else int(key)
        return {"question": row["question"], "options": options, "answer_idx": answer_idx}
    question = row.get("question") or row.get("query") or row.get("premise")
    options = row.get("choices") or row.get("options")
    if options is None:  # option_a..option_d style
        options = [row[k] for k in ("option_a", "option_b", "option_c", "option_d") if k in row]
    if isinstance(options, str):  # some HF configs store choices as a repr'd list string
        options = ast.literal_eval(options)
    ans = row.get("answer", row.get("label"))
    if isinstance(ans, str) and ans.strip().upper() in LETTERS:
        answer_idx = LETTERS.index(ans.strip().upper())
    else:
        answer_idx = int(ans)
    return {"question": question, "options": list(options), "answer_idx": answer_idx}


def first_token_logprob_map(request_output):
    """{decoded_token: logprob} for the first generated token of a vLLM RequestOutput."""
    lp = request_output.outputs[0].logprobs[0]  # Dict[int, Logprob]
    out = {}
    for entry in lp.values():
        tok = getattr(entry, "decoded_token", None)
        if tok is not None:
            out[tok] = entry.logprob
    return out


def option_letter_logprobs(logprob_map, letters):
    """{letter: logprob} over the option letters (stripped, upper-cased, max on collision),
    before renormalisation."""
    out = {}
    for tok, lp in logprob_map.items():
        k = tok.strip().upper()
        if k in letters and (k not in out or lp > out[k]):
            out[k] = lp
    return out


def option_mass(letter_logprobs):
    """Total first-token probability on the option letters before renormalisation.
    Low values flag format non-compliance rather than uncertainty."""
    return float(sum(math.exp(v) for v in letter_logprobs.values()))


def _versions():
    """Library versions for the run manifest; None for a library that is not installed."""
    out = {}
    for pkg in ("vllm", "transformers", "torch", "datasets"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _model_revision(model):
    """Commit hash of the newest cached snapshot of ``model``, or None (no network)."""
    from huggingface_hub import CacheNotFound, scan_cache_dir

    try:
        repos = scan_cache_dir().repos
    except CacheNotFound:
        return None
    for repo in repos:
        if repo.repo_id == model:
            revs = sorted(repo.revisions, key=lambda r: r.last_modified or 0)
            return revs[-1].commit_hash if revs else None
    return None


def _write_manifest(out_path, model, task, lang, arm, elicitation, sp, config, counts,
                    n_items, translate_test=False, instruction_language="en", extra=None):
    """Write the run manifest to <out>.meta.json. ``extra`` holds arm-specific fields placed
    before the dataset block."""
    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": model, "task": task, "lang": lang, "arm": arm,
        "elicitation": elicitation, "translate_test": translate_test,
        "instruction_language": instruction_language,
        **(extra or {}),
        "dataset": {"repo": TASK_SOURCE[task][0], "split": "test", "n_items": n_items},
        "decoding": {"temperature": sp.temperature, "max_tokens": sp.max_tokens,
                     "n": sp.n, "logprobs_topk": sp.logprobs},
        "config": config,
        "model_revision": _model_revision(model),
        "versions": _versions(),
        "counts": counts,
    }
    with open(str(out_path) + ".meta.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)


def _sample_items(items, n, seed=0):
    """Seeded random subsample of n items in original order.

    Benchmarks are index-aligned across languages, so a fixed seed selects the same items
    in every language (unlike --limit, which is biased on subject-ordered Global-MMLU).
    """
    if n >= len(items):
        return items
    idx = np.random.default_rng(seed).choice(len(items), size=n, replace=False)
    return [items[i] for i in sorted(int(i) for i in idx)]


def _target_instruction(lang, arm, path=None):
    """Target-language instruction for (lang, arm) from africal/target_instructions.json.

    The JSON holds NLLB translations generated by scripts/gen_target_instructions.py.
    """
    path = Path(path) if path else Path(__file__).with_name("target_instructions.json")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: generate it with "
                                "python -m scripts.gen_target_instructions")
    with open(path) as f:
        payload = json.load(f)
    if lang not in payload:
        raise KeyError(f"no target-language instruction for lang {lang!r} "
                       f"(have: {sorted(k for k in payload if not k.startswith('_'))})")
    key = "verbalised" if arm == "verbalised" else "letter_only"
    return payload[lang][key]


def distinct_rotations(items, n_rotations):
    """Clamp n_rotations to the option count: a cyclic shift by K repeats shift 0 and would
    double-weight one option order."""
    n_opts_min = min(len(it["options"]) for it in items)
    return min(n_rotations, n_opts_min)


def _build_rotation(items, rot, arm, instruction_language, target_instruction=None):
    """Rotate each option list by ``rot`` and return (prompts, gold indices, letter sets).

    Position i holds original option (i + rot) % K, so the gold index becomes (orig - rot) % K.
    """
    prompts, new_answers, letter_sets = [], [], []
    for it in items:
        opts = it["options"]
        K = len(opts)
        shifted = [opts[(i + rot) % K] for i in range(K)]
        new_a = (it["answer_idx"] - rot) % K
        p, letters = build_mcq_prompt(it["question"], shifted, arm=arm,
                                       instruction_language=instruction_language,
                                       target_instruction=target_instruction)
        prompts.append(p)
        new_answers.append(new_a)
        letter_sets.append(letters)
    return prompts, new_answers, letter_sets


def _llm_kwargs(model, dtype, gpus, max_model_len, quantization=None, revision=None):
    """Keyword arguments for vLLM's LLM(). quantization=None lets vLLM detect it from the
    checkpoint; an explicit value ('awq', 'gptq', 'fp8', ...) forces it. revision pins the
    model and tokenizer to a Hub commit."""
    kwargs = dict(model=model, dtype=dtype, tensor_parallel_size=gpus,
                  enforce_eager=True, max_model_len=max_model_len)
    if quantization:
        kwargs["quantization"] = quantization
    if revision:
        kwargs["revision"] = kwargs["tokenizer_revision"] = revision
    return kwargs


def _readout(arm, request_output, letters):
    """(conf, extra) for one vLLM RequestOutput.

    ``conf`` is (pred_idx, confidence) or None. ``extra`` holds arm-specific row fields kept
    for auditing: ``raw_text`` (verbalised), or ``sc_votes`` and ``sc_texts`` (self-consistency;
    texts after <think> stripping, votes None where a sample did not parse).
    """
    o = request_output
    if arm == "token_prob":
        lp_map = first_token_logprob_map(o)
        conf = option_logprob_confidence(lp_map, letters)
        olp = option_letter_logprobs(lp_map, letters)
        return conf, {"option_logprobs": olp, "option_mass": option_mass(olp)}
    if arm == "verbalised":
        raw = o.outputs[0].text
        return parse_verbalised(strip_thinking(raw), letters), {"raw_text": raw}
    if arm == "self_consistency":
        answers = [strip_thinking(c.text) for c in o.outputs]
        conf = self_consistency_confidence(answers, letters)
        votes = [parse_letter(a, letters) for a in answers]
        return conf, {"sc_votes": votes, "sc_texts": answers}
    raise ValueError(f"unknown arm: {arm}")


def run(model, task, lang, arm, instruction_language, n_samples, dtype, gpus, limit, out_path,
        n_rotations=1, max_model_len=4096, quantization=None, enable_thinking=False,
        thinking_max_tokens=1024, translate_test=False, sample=None, sample_seed=0, llm=None):
    """Run one cell and return the parse rate. Pass ``llm`` to reuse a loaded vLLM engine
    across cells; otherwise one is built here."""
    if enable_thinking and arm == "token_prob":
        raise ValueError("token_prob cannot use enable_thinking: the first generated token "
                         "would be <think>, not an option letter.")
    if translate_test and arm != "token_prob":
        raise ValueError("translate-test is defined for the token_prob arm only.")
    if translate_test and lang == "eng":
        raise ValueError("translate-test is meaningless for English source items.")
    if translate_test and instruction_language != "en":
        raise ValueError("translate-test uses the English-instruction path; "
                         "--instruction-language must be en.")
    # Resolve the target-language instruction before any GPU work so a missing JSON fails early.
    target_instruction = None
    if instruction_language != "en":
        target_instruction = _target_instruction(lang, arm)
    from vllm import LLM, SamplingParams

    rows = load_raw(task, lang)
    if translate_test:
        # NLLB is loaded and freed here, before the vLLM engine claims the GPU.
        from africal.translate import translate_rows
        rows = translate_rows(rows, task, lang)
    items = [dict(it, _orig_id=i) for i, it in enumerate(normalise_row(r) for r in rows)]
    if sample:
        items = _sample_items(items, sample, sample_seed)
    if limit:
        items = items[:limit]

    if llm is None:
        llm = LLM(**_llm_kwargs(model, dtype, gpus, max_model_len, quantization))
    # Base models define no chat template; fall back to raw-prompt generate().
    _tok = llm.get_tokenizer()
    use_chat = getattr(_tok, "chat_template", None) is not None

    if arm == "token_prob":
        sp = SamplingParams(temperature=0.0, max_tokens=4, logprobs=20)
    elif arm == "verbalised":
        # With thinking on, the answer follows the trace, so allow room for both.
        sp = SamplingParams(temperature=0.0,
                            max_tokens=(thinking_max_tokens if enable_thinking else 48))
    elif arm == "self_consistency":
        sp = SamplingParams(temperature=0.7, n=n_samples,
                            max_tokens=(thinking_max_tokens if enable_thinking else 4))
    else:
        raise ValueError(f"unknown arm: {arm}")

    # Translate-test rows carry their own arm name so analysis keyed on (model, lang, arm)
    # keeps them apart from the token_prob rows.
    arm_tag = "translate_test" if translate_test else arm

    clamped = distinct_rotations(items, n_rotations)
    if clamped != n_rotations:
        print(f"note: clamping n_rotations {n_rotations} -> {clamped} "
              f"(cyclic shifts repeat beyond the option count)")
        n_rotations = clamped

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n_parsed = n_total = 0
    with open(out_path, "w") as f:
        for rot in range(n_rotations):
            prompts, new_answers, letter_sets = _build_rotation(
                items, rot, arm, instruction_language, target_instruction=target_instruction
            )
            if use_chat:
                # Non-reasoning chat templates ignore enable_thinking.
                outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], sp,
                                chat_template_kwargs={"enable_thinking": enable_thinking})
            else:
                outs = llm.generate(prompts, sp)
            for i, (ans, letters, o) in enumerate(zip(new_answers, letter_sets, outs)):
                conf, extra = _readout(arm, o, letters)
                pred, c = (conf if conf else (None, None))
                n_total += 1
                if pred is not None:
                    n_parsed += 1
                out_row = {
                    # Full-dataset index, so joins across languages and runs survive --sample.
                    "id": items[i]["_orig_id"], "rotation": rot,
                    "model": model, "task": task, "lang": lang, "arm": arm_tag,
                    "instruction_language": instruction_language,
                    "pred": pred, "confidence": c, "answer_idx": ans,
                    "correct": (None if pred is None else int(pred == ans)),
                    **extra,
                }
                item_meta = items[i].get("meta")
                if item_meta:
                    out_row["meta"] = item_meta
                f.write(json.dumps(out_row) + "\n")
    _write_manifest(
        out_path, model, task, lang, arm_tag, arm, sp,
        config={"dtype": dtype, "gpus": gpus, "quantization": quantization,
                "enable_thinking": enable_thinking, "thinking_max_tokens": thinking_max_tokens,
                "max_model_len": max_model_len, "n_rotations": n_rotations,
                "n_samples": n_samples, "limit": limit,
                "sample": sample, "sample_seed": sample_seed},
        counts={"n_total": n_total, "n_parsed": n_parsed,
                "parse_rate": (n_parsed / n_total if n_total else None)},
        n_items=len(items), translate_test=translate_test,
        instruction_language=instruction_language)
    print(f"wrote {n_total} rows ({n_parsed} parsed) across {n_rotations} rotation(s) -> {out_path}")
    return (n_parsed / n_total) if n_total else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--task", required=True, choices=list(TASK_SOURCE))
    ap.add_argument("--lang", required=True)
    ap.add_argument("--arm", choices=["token_prob", "verbalised", "self_consistency"],
                    default="token_prob")
    ap.add_argument("--instruction-language", default="en")
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quantization", default=None,
                    help="vLLM quantization: awq, awq_marlin, gptq, fp8, ... (default: auto-detect from checkpoint)")
    ap.add_argument("--gpus", type=int, default=1, help="tensor_parallel_size")
    ap.add_argument("--limit", type=int, default=None,
                    help="take the first N items (biased on sorted datasets; prefer --sample)")
    ap.add_argument("--sample", type=int, default=None,
                    help="seeded random subsample of N items (same items in every language)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--n-rotations", type=int, default=1,
                    help="cyclic option rotations per item (controls for position bias)")
    ap.add_argument("--max-model-len", type=int, default=4096, help="vLLM context length")
    ap.add_argument("--translate-test", action="store_true",
                    help="MT the in-language fields to English (NLLB, cached) before the normal "
                         "token_prob path; output arm tag becomes 'translate_test'")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="enable reasoning models' <think> trace (Qwen3 etc.); verbalised/self_consistency only")
    ap.add_argument("--thinking-max-tokens", type=int, default=1024,
                    help="generation budget under --enable-thinking (trace + answer); raise --max-model-len to match")
    ap.add_argument("--out", default=None)
    ap.add_argument("--inspect", action="store_true", help="print dataset schema + one example, then exit")
    args = ap.parse_args()

    if args.inspect:
        ds = load_raw(args.task, args.lang)
        print("split size:", len(ds))
        print("columns:", ds.column_names)
        print("example[0]:", json.dumps(ds[0], ensure_ascii=False, default=str)[:1200])
        return

    if not args.model:
        ap.error("--model required unless --inspect")
    arm_name = "translate_test" if args.translate_test else args.arm
    out = args.out or (f"results/{Path(args.model).name}-{args.task}-{args.lang}-{arm_name}-"
                       f"{args.instruction_language}.jsonl")
    run(args.model, args.task, args.lang, args.arm, args.instruction_language,
        args.n_samples, args.dtype, args.gpus, args.limit, out, n_rotations=args.n_rotations,
        max_model_len=args.max_model_len, quantization=args.quantization,
        enable_thinking=args.enable_thinking, thinking_max_tokens=args.thinking_max_tokens,
        translate_test=args.translate_test, sample=args.sample, sample_seed=args.sample_seed)


if __name__ == "__main__":
    main()
