"""Translate-test support: NLLB translation of benchmark fields into English.

The in-language fields of each raw row (TASK_FIELDS) are translated before normalise_row, so
the prompt scaffolding stays English. Translations are cached per (task, lang) under
results/translate_cache/. torch and transformers are imported lazily.
"""
from __future__ import annotations

import ast
import json
import os

# ISO-639-3 -> FLORES-200 source codes for NLLB (swa and orm as in run_vllm.BELEBELE_LANG).
# The NLLB tokenizer raises on an unknown code, so a wrong entry fails at cache-build time.
FLORES_SRC = {
    "swa": "swh_Latn", "hau": "hau_Latn", "yor": "yor_Latn", "amh": "amh_Ethi",
    "zul": "zul_Latn", "xho": "xho_Latn", "ibo": "ibo_Latn", "sna": "sna_Latn",
    "kin": "kin_Latn", "sot": "sot_Latn", "lug": "lug_Latn", "lin": "lin_Latn",
    "wol": "wol_Latn", "orm": "gaz_Latn", "twi": "twi_Latn", "ewe": "ewe_Latn",
}
FLORES_TGT = "eng_Latn"
NLLB_MODEL = "facebook/nllb-200-distilled-600M"

# Per-task raw fields with in-language content: ("str", field) or ("list", field).
# Fields absent from a row are skipped.
TASK_FIELDS = {
    "afrimmlu": [("str", "question"), ("list", "choices")],
    "afrixnli": [("str", "premise"), ("str", "hypothesis")],
    "belebele": [("str", "flores_passage"), ("str", "question"),
                 ("str", "mc_answer1"), ("str", "mc_answer2"),
                 ("str", "mc_answer3"), ("str", "mc_answer4")],
    "global_mmlu": [("str", "question"), ("str", "option_a"), ("str", "option_b"),
                    ("str", "option_c"), ("str", "option_d")],
}


class NLLBTranslator:
    """Lazy NLLB wrapper: nothing heavy is imported until translate() is called."""

    def __init__(self, model_name=NLLB_MODEL, device=None, batch_size=16, max_length=512):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self._tok = None

    def _load(self, src_flores):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tok = AutoTokenizer.from_pretrained(self.model_name, src_lang=src_flores)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    def translate(self, texts, src_flores):
        """Translate strings from src_flores to English; returns a same-length list."""
        import torch

        if self._model is None or getattr(self._tok, "src_lang", None) != src_flores:
            self._load(src_flores)
        out = []
        bos = self._tok.convert_tokens_to_ids(FLORES_TGT)
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = [t if t else "" for t in texts[i:i + self.batch_size]]
                enc = self._tok(batch, return_tensors="pt", padding=True, truncation=True,
                                max_length=self.max_length).to(self.device)
                gen = self._model.generate(**enc, forced_bos_token_id=bos,
                                           max_length=self.max_length)
                out.extend(self._tok.batch_decode(gen, skip_special_tokens=True))
        return out

    def free(self):
        """Release the MT model before loading vLLM (GPU memory)."""
        import torch

        self._model = None
        self._tok = None
        torch.cuda.empty_cache()


def _collect_texts(rows, spec):
    """Flatten the rows' in-language texts into one list plus a (row, kind, field, n) plan."""
    texts, plan = [], []
    for ri, row in enumerate(rows):
        for kind, field in spec:
            if field not in row or row[field] is None:
                continue
            if kind == "str":
                plan.append((ri, kind, field, 1))
                texts.append(str(row[field]))
            else:  # list
                val = row[field]
                # AfriMMLU stores `choices` as a repr'd list string; list() on it would split
                # characters. Parse it as normalise_row does.
                if isinstance(val, str):
                    try:
                        val = ast.literal_eval(val)
                    except (ValueError, SyntaxError):
                        val = [val]
                vals = list(val)
                plan.append((ri, kind, field, len(vals)))
                texts.extend(str(v) for v in vals)
    return texts, plan


def _scatter_texts(rows, plan, translated):
    """Inverse of _collect_texts: new list of dicts with translated fields replaced."""
    out = [dict(row) for row in rows]
    pos = 0
    for ri, kind, field, n in plan:
        if kind == "str":
            out[ri][field] = translated[pos]
        else:
            out[ri][field] = translated[pos:pos + n]
        pos += n
    return out


def cache_path(task, lang, cache_dir="results/translate_cache"):
    return os.path.join(cache_dir, f"{task}_{lang}.json")


def translate_rows(rows, task, lang, translator=None, cache_dir="results/translate_cache"):
    """Return copies of ``rows`` with in-language fields translated to English, using the
    (task, lang) cache when it matches. ``translator`` defaults to an NLLBTranslator."""
    if task not in TASK_FIELDS:
        raise ValueError(f"translate-test not supported for task {task!r} "
                         f"(supported: {sorted(TASK_FIELDS)})")
    if lang not in FLORES_SRC:
        raise ValueError(f"no FLORES source code for lang {lang!r} (English needs no translation)")
    rows = [dict(r) for r in rows]
    spec = TASK_FIELDS[task]
    path = cache_path(task, lang, cache_dir)
    texts, plan = _collect_texts(rows, spec)

    if os.path.exists(path):
        with open(path) as f:
            payload = json.load(f)
        if payload.get("n_texts") == len(texts):
            return _scatter_texts(rows, plan, payload["translated"])
        # Text count changed (e.g. a different --limit): retranslate rather than misalign.

    if translator is None:
        translator = NLLBTranslator()
    translated = translator.translate(texts, FLORES_SRC[lang])
    if len(translated) != len(texts):
        raise RuntimeError(f"translator returned {len(translated)} texts for {len(texts)} inputs")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"task": task, "lang": lang, "mt_model": translator.model_name,
                   "src_flores": FLORES_SRC[lang], "n_texts": len(texts),
                   "translated": translated}, f, ensure_ascii=False)
    translator.free()
    return _scatter_texts(rows, plan, translated)
