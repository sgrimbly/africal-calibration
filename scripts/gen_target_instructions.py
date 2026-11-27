#!/usr/bin/env python3
"""Machine-translate the English prompt instructions into the 16 target languages.

Translates the letter-only and verbalised instructions from africal.prompts with NLLB-200 and
writes africal/target_instructions.json, which run_vllm loads for --instruction-language
target. CPU is fine.

    python -m scripts.gen_target_instructions
"""
from __future__ import annotations

import json

from africal.prompts import INSTRUCTIONS
from africal.translate import FLORES_SRC, NLLB_MODEL

OUT = "africal/target_instructions.json"

# letter_only serves token_prob and self_consistency.
SOURCES = {
    "letter_only": INSTRUCTIONS["token_prob"],
    "verbalised": INSTRUCTIONS["verbalised"],
}


def main():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(device).eval()

    payload = {"_meta": {"mt_model": NLLB_MODEL, "sources": SOURCES}}
    # The target language is set per call via the forced BOS token.
    tok = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang="eng_Latn")
    for lang, flores in sorted(FLORES_SRC.items()):
        entry = {}
        for key, text in SOURCES.items():
            enc = tok(text, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(flores),
                                     max_length=256)
            entry[key] = tok.batch_decode(gen, skip_special_tokens=True)[0]
        payload[lang] = entry
        print(f"{lang} ({flores}): {entry['letter_only'][:60]}...")

    with open(OUT, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
