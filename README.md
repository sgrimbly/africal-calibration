# africal-calibration

Code and data for the EACL 2027 Findings paper *Equal Difficulty, Unequal Confidence: LLM Calibration and Abstention in African Languages* (St John Grimbly, University of Cape Town). The paper is on arXiv as [2611.39022](https://arxiv.org/abs/2611.39022).

The paper measures how well the confidence of open-weight language models tracks their correctness in 16 African languages and English, on AfriMMLU, AfriXNLI, Uhura ARC-Easy, Belebele and Global-MMLU. It compares each African-language result with English and asks how much of the gap remains when the English questions are matched for difficulty. This repository contains the inference harness, the item-level results for every model, language and question, and the scripts that compute every number and figure in the paper from those results.

## Setup

The analysis runs on a CPU. We used Python 3.14 with the package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Re-running the models also needs a GPU and vLLM (see [Running the models](#running-the-models)).

## Data

`results/analysis/items_*.csv` are the item-level results. Each row is one model answering one question in one language under one option rotation, with the columns `model, lang, id, rotation, conf, correct`. A file name gives the benchmark, the confidence signal and the model set:

- signal: `tp` token probability, `verb` verbalised confidence, `sc` self-consistency over 10 samples, `sc40` over 40 samples, `tt` token probability on machine-translated questions;
- `lad10`: ten models, the five Qwen2.5 sizes from 1.5B to 32B, Qwen3-8B, Qwen3-32B, Llama-3.1-8B, aya-expanse-8b and gemma-2-9b;
- `cap7`: the seven of those models at 7B or above other than Qwen2.5-14B; `capable`: Qwen2.5-7B, Qwen3-8B and aya-expanse-8b;
- `belebele`, `global_mmlu`, `gmmid`, `sc` and `tt`: the ten models without the two 32B models; `belebele_anchored` adds them back. `gmmid` holds six non-African Global-MMLU languages.
- `uhura_arc`: Uhura ARC-Easy in five African languages and English, for Qwen2.5-7B, Qwen3-8B, Llama-3.1-8B, aya-expanse-8b and gemma-2-9b.

The other inputs are `afrimmlu_id_subject.csv` (the subject of each AfriMMLU question), `afrimmlu_mmlu_redux_map.csv` (MMLU-Redux 2.0 labels for the questions it covers), `fertility_qwen25.csv` (Qwen2.5 tokenizer fertility and CC-100 corpus size per language, from `scripts/tokenizer_fertility.py`), `wiki_articles.csv` (Wikipedia article counts per language) and `metabench/` (outside question difficulty).

The metabench difficulty was built by `scripts/metabench_difficulty.py` from the metabench data ([Zenodo record 12819251](https://zenodo.org/records/12819251)) together with AfriMMLU and MMLU from the Hugging Face Hub. It is included, so the rest of the pipeline needs neither source.

The GitHub release has two downloads, each unpacked at the repository root with `tar xzf`:

- `results.tar.gz`: every analysis output and figure from a full run of `reproduce_paper.sh`, so each number in the paper, and the further checks behind it, can be read without re-running anything;
- `run_records.tar.gz`: the per-item records of the 476 runs that the own-answer prompt audit reads (prediction, confidence and correctness for each question, the generated reply for verbalised runs, and option log-probabilities for token-probability runs), and a manifest for each of 1,698 inference runs (model revision, decoding settings, library versions and parse rate). Only the prompt audit and its two figures need it; without it, `reproduce_paper.sh` skips them and runs everything else.

## Reproducing the paper

```bash
bash scripts/reproduce_paper.sh
```

This runs every analysis in the paper with the bootstrap sizes and seeds the paper reports and writes the outputs to `results/analysis/` and the figures to `paper/figures/`. It takes about five hours on a 12-core machine, mostly in the 10,000-replicate bootstraps. To check that everything runs, use 40 replicates throughout:

```bash
QUICK=1 bash scripts/reproduce_paper.sh
```

The bootstraps use fixed seeds, and runs give identical output when `PYTHONHASHSEED=0` is set, which the script does. Each script runs from the repository root as a module, for example `python -m scripts.paper_tables`, and its docstring gives its inputs and outputs.

| Analysis | Script |
|---|---|
| Reference-set sensitivity: hard tail, difficulty tilt and equal-difficulty AUROC (Figure 1) | `reference_set_sensitivity.py`, `fig_reference_set.py` |
| Stress tests of the hard tail: MMLU-Redux label errors, model-family leakage, item influence, language pooling | `design_stress_tests.py` |
| Questions to remove before the equal-difficulty contrast reaches zero | `adjusted_gap_removals.py` |
| Accuracy and AUROC within difficulty deciles | `within_decile_accuracy.py` |
| Outside question difficulty from metabench | `metabench_difficulty.py` |
| Matched-accuracy contrasts under the own-model hard tail, with equivalence tests | `matched_accuracy_bootstrap.py`, `matching_specification.py`, `matched_boot_perlang.py`, `per_subject_decoupling.py` |
| Robustness checks of the own-model hard tail | `matched_robustness.py` |
| High-accuracy pooled and matched tests | `highacc_pooled.py`, `highacc_matched.py` |
| Selection checks | `selection_bound_corrected.py`, `selection_diagnostic.py`, `positivity_diagnostic.py`, `validate_selection_slope.py`, `within_african_smoothness.py`, `ece_sample_matched.py` |
| Own-answer prompts, subject support and the accuracy floor (Figure 3) | `response_prompt_audit.py`, `response_subject_support.py`, `response_floor_sensitivity.py`, `fig_sayknow_compact.py` |
| Translate-test | `translate_test.py`, `translate_test_equal_difficulty.py` |
| Per-model summary tables, the accuracy-AUROC slopes, the above-chance counts and the Uhura ARC-Easy gap | `paper_tables.py`, `matched_accuracy_bootstrap.py` |
| Fixed-accuracy ranking headroom and recalibration | `c2mr_ranker_headroom.py`, `c2mr_ci.py`, `recalibration_test.py`, `sc40_intervention.py` |
| Mixed-effects and null-model fits, non-African languages, parse rates | `mixed_effects.py`, `null_model.py`, `mid_resource_languages.py`, `parse_rate_audit.py` |
| Other numbers in the text (per-language translate-test deltas, C2MR fits, the Williams test) | `paper_numbers.py` |
| Figures | `fig_teaser.py`, `make_paper_figures.py`, `fig_forest.py`, `fig_forest_perlang.py` |
| Item-level CSVs from generation files, and the AfriXNLI rotation fix (already applied) | `build_items_csv.py`, `fix_afrixnli_rotation.py` |

## Running the models

`africal/run_vllm.py` runs one model on one task, language and confidence signal, and writes a JSONL file of generations with a manifest beside it. `scripts/sweep.py` loads a model once and runs the whole grid of tasks, languages and confidence signals:

```bash
python -m scripts.sweep --model Qwen/Qwen2.5-7B-Instruct --name Qwen2.5-7B-Instruct \
    --out-dir results --n-rotations 4
```

`scripts/mmlu_sanity_check.py` compares a model's English MMLU accuracy with the provider's reported figure before a sweep. `scripts/build_items_csv.py` builds the item-level CSVs from the generation files, and `scripts/fix_afrixnli_rotation.py` then drops the fourth option rotation from the AfriXNLI CSVs, because AfriXNLI has three options and that rotation repeats the first. Both have already been applied to the included CSVs. The prompts are in English throughout. `scripts/gen_target_instructions.py` generates translated instructions for the harness's target-language option, which the paper does not use.

## Licence

The code is released under the MIT licence (see `LICENSE`). The item-level results contain question identifiers, confidences and correctness, but no benchmark text. AfriMMLU, AfriXNLI, Belebele, Uhura, Global-MMLU, MMLU-Redux and metabench remain under their own licences.

## Citation

```bibtex
@inproceedings{grimbly2027africal,
  title     = {Equal Difficulty, Unequal Confidence: {LLM} Calibration and Abstention in {A}frican Languages},
  author    = {Grimbly, St John},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027},
  eprint    = {2611.39022},
  archivePrefix = {arXiv}
}
```
