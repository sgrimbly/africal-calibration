#!/usr/bin/env bash
# Regenerate every analysis output and figure in the paper from the item-level CSVs.
#
#   bash scripts/reproduce_paper.sh            # bootstrap sizes used in the paper (about 5 h on 12 cores)
#   QUICK=1 bash scripts/reproduce_paper.sh    # 40 bootstrap replicates everywhere, to check that it runs
#
# Outputs go to results/analysis/ and paper/figures/. Scripts that print their results have that
# output saved under results/analysis/ as well.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 MPLBACKEND=Agg
P="${PYTHON:-python}"
A=results/analysis
MB=$A/metabench
CAP7=Llama-3.1-8B-Instruct,Qwen2.5-32B-Instruct-AWQ,Qwen2.5-7B-Instruct,Qwen3-32B-AWQ,Qwen3-8B,aya-expanse-8b,gemma-2-9b-it
if [ -n "${QUICK:-}" ]; then B1=40; B2=40; B5=40; B10=40; ND=10; STEPS=5
else B1=1000; B2=2000; B5=5000; B10=10000; ND=200; STEPS=240; fi

FAILED=()
run() {
  echo "== $*"
  "$@" || FAILED+=("$*")
}
save() {  # save FILE cmd...: for scripts that print their results instead of writing a file
  local out="$1"; shift
  echo "== $* > $out"
  "$@" > "$out" || FAILED+=("$*")
}

mkdir -p paper/figures

# Sensitivity to the English reference set (Figure 1 and its appendix).
refset() { run "$P" -m scripts.reference_set_sensitivity --n-boot "$B2" "$@"; }
refset
refset --models 7b+ --tasks afrimmlu_tp,afrixnli_tp --out $A/reference_set_7bplus
refset --tasks afrimmlu_tp --models $CAP7 --out $A/reference_set_cap7
refset --tasks afrimmlu_tp --models all --difficulty-csv $MB/difficulty_metabench_all.csv --out $A/reference_set_metabench
refset --tasks afrimmlu_tp --models 7b+ --difficulty-csv $MB/difficulty_metabench_all.csv --out $A/reference_set_metabench_7bplus
refset --tasks afrimmlu_tp --models $CAP7 --difficulty-csv $MB/difficulty_metabench_all.csv --out $A/reference_set_metabench_cap7
refset --tasks afrimmlu_tp --models all --difficulty-csv $MB/difficulty_metabench_noqwen.csv --out $A/reference_set_metabench_noqwen
refset --tasks afrimmlu_verb --difficulty-csv $MB/difficulty_metabench_all.csv --out $A/reference_set_metabench_verb
run "$P" -m scripts.design_stress_tests --n-boot "$B2"
run "$P" -m scripts.adjusted_gap_removals --models all --difficulty-csv own --max-steps "$STEPS"
run "$P" -m scripts.within_decile_accuracy --out $A/within_decile_accuracy/report.txt
run "$P" -m scripts.fig_reference_set --estimates $A/reference_set_metabench_cap7/afrimmlu_tp --out paper/figures/reference_set
# The metabench difficulty CSVs are shipped. Rebuilding them needs the metabench data
# (Zenodo record 12819251) and the AfriMMLU and MMLU datasets from the Hugging Face Hub:
#   python -m scripts.metabench_difficulty --metabench-dir <metabench>/benchmark-data

# Own-answer prompts, subject support and the accuracy floor.
run "$P" -m scripts.response_subject_support --n-boot "$B2"
run "$P" -m scripts.response_floor_sensitivity --n-boot "$B2" --seed 20260915 --out $A/response/floor
run "$P" -m scripts.response_floor_sensitivity --tasks "" --include-lad10 --n-boot "$B2" --seed 20260915 --out $A/response/floor/lad10_secondary
# The prompt audit and its two figures read the per-item run records from the release download.
if [ -d results/raw_response_2026-09-15 ]; then
  run "$P" -m scripts.response_prompt_audit --n-boot "$B2"
  run "$P" -m scripts.fig_sayknow_compact --out-dir $A/response/prompt/figures --audit-dir $A/response/prompt
  run "$P" -m scripts.make_paper_figures --sayknow-only --out-dir $A/response/prompt/figures --audit-dir $A/response/prompt
  mkdir -p paper/figures/response_2026-09-15
  cp $A/response/prompt/figures/{p1_sayknow_compact,saysknow}.pdf paper/figures/response_2026-09-15/
else
  echo "== skipping the own-answer prompt audit and its figures: unpack run_records.tar.gz at the repository root"
fi

# Matched-accuracy contrasts, translate-test, ranking headroom and recalibration.
run "$P" -m scripts.matching_specification --csv $A/items_lad10_afrimmlu_tp.csv --task "AfriMMLU token probability, 10 models" --n-boot "$B10" --out $A/matching_spec_afrimmlu_tp_b10000.txt
run "$P" -m scripts.translate_test --n-boot "$B10" --out $A/translate_test_b10000.txt
run "$P" -m scripts.translate_test_equal_difficulty --n-boot "$B2" --out $A/translate_test_equal_difficulty/report_b2000.txt
run "$P" -m scripts.c2mr_ranker_headroom --csv $A/items_cap7_afrimmlu_tp.csv --task "AfriMMLU fixed-accuracy ranking headroom" --n-boot "$B5" --out $A/c2mr_ranker_headroom_b5000.txt
save $A/c2mr_ci.txt "$P" -m scripts.c2mr_ci --csv $A/items_cap7_afrimmlu_tp.csv --n-boot "$B5"
run "$P" -m scripts.paper_numbers
save $A/recal_afrimmlu.txt "$P" -m scripts.recalibration_test --csv $A/items_cap7_afrimmlu_tp.csv
save $A/recal_afrimmlu_verb.txt "$P" -m scripts.recalibration_test --csv $A/items_cap7_afrimmlu_verb.csv
save $A/recal_afrixnli.txt "$P" -m scripts.recalibration_test --csv $A/items_cap7_afrixnli_tp.csv
run "$P" -m scripts.sc40_intervention
save $A/matched_sc_afrimmlu.txt "$P" -m scripts.matched_accuracy_bootstrap --csv $A/items_sc_afrimmlu.csv --task "AfriMMLU self-consistency (8 models)" --n-boot "$B2"
save $A/matched_sc40_afrimmlu.txt "$P" -m scripts.matched_accuracy_bootstrap --csv $A/items_sc40_afrimmlu.csv --task "AfriMMLU self-consistency, 40 samples" --n-boot "$B2"
save $A/matched_boot_afrimmlu_lad10_tp.txt "$P" -m scripts.matched_accuracy_bootstrap --csv $A/items_lad10_afrimmlu_tp.csv --task "AfriMMLU token probability (10 models)" --n-boot "$B2"
save $A/matched_boot_afrixnli_cap7_tp.txt "$P" -m scripts.matched_accuracy_bootstrap --csv $A/items_cap7_afrixnli_tp.csv --task "AfriXNLI token probability (7 models)" --n-boot "$B2"
save $A/matched_boot_afrimmlu_cap7_verb.txt "$P" -m scripts.matched_accuracy_bootstrap --csv $A/items_cap7_afrimmlu_verb.csv --task "AfriMMLU verbalised confidence (7 models)" --n-boot "$B2"
save $A/matched_boot_uhura_arc_tp.txt "$P" -m scripts.matched_accuracy_bootstrap --csv $A/items_uhura_arc_tp.csv --task "Uhura ARC-Easy token probability (5 models)" --n-boot "$B2"
run "$P" -m scripts.matched_boot_perlang --n-boot "$B2" --out $A/matched_boot_perlang_afrimmlu_tp.txt
save $A/per_subject_afrimmlu.txt "$P" -m scripts.per_subject_decoupling
save $A/paper_tables.txt "$P" -m scripts.paper_tables

# Selection, robustness and high-accuracy checks.
run "$P" -m scripts.highacc_pooled --csv $A/items_belebele_anchored_tp.csv --n-boot "$B2" --out $A/highacc_pooled_belebele.txt
run "$P" -m scripts.highacc_pooled --csv $A/items_lad10_afrimmlu_tp.csv --models Qwen2.5-32B-Instruct-AWQ,Qwen3-32B-AWQ --label "32B models on AfriMMLU, 10-model donor roster" --n-boot "$B10" --out $A/highacc_32b_afrimmlu_b10000.txt
run "$P" -m scripts.highacc_pooled --csv $A/items_cap7_afrixnli_tp.csv --models Qwen2.5-32B-Instruct-AWQ,Qwen3-32B-AWQ --label "32B models on AfriXNLI, 7-model donor roster" --n-boot "$B10" --out $A/highacc_32b_afrixnli_b10000.txt
save $A/highacc_matched.txt "$P" -m scripts.highacc_matched
save $A/selection_bound_corrected_afrimmlu.txt "$P" -m scripts.selection_bound_corrected --csv $A/items_lad10_afrimmlu_tp.csv --n-boot "$B1" --n-cell-boot "$B5"
save $A/selection_bound_corrected_belebele.txt "$P" -m scripts.selection_bound_corrected --csv $A/items_belebele_tp.csv --task belebele --n-boot "$B1" --n-cell-boot "$B5"
save $A/matched_robustness_lad10.txt "$P" -m scripts.matched_robustness --csv $A/items_lad10_afrimmlu_tp.csv --n-boot "$B2"
save $A/matched_robustness_afrixnli.txt "$P" -m scripts.matched_robustness --csv $A/items_cap7_afrixnli_tp.csv --task afrixnli --n-boot "$B2"
save $A/matched_robustness_belebele.txt "$P" -m scripts.matched_robustness --csv $A/items_belebele_tp.csv --task belebele --n-boot "$B2"
save $A/ece_sample_matched_afrimmlu.txt "$P" -m scripts.ece_sample_matched --csv $A/items_lad10_afrimmlu_tp.csv --n-draws "$ND"
save $A/ece_sample_matched_belebele.txt "$P" -m scripts.ece_sample_matched --csv $A/items_belebele_tp.csv --task belebele --n-draws "$ND"
save $A/selection_diagnostic_afrimmlu.txt "$P" -m scripts.selection_diagnostic
save $A/within_african_smoothness.txt "$P" -m scripts.within_african_smoothness --n-boot "$B5"
save $A/positivity_diagnostic.txt "$P" -m scripts.positivity_diagnostic
save $A/mixed_effects_afrimmlu.txt "$P" -m scripts.mixed_effects
save $A/null_model_afrimmlu.txt "$P" -m scripts.null_model
run "$P" -m scripts.mid_resource_languages
save $A/parse_rate_audit.txt "$P" -m scripts.parse_rate_audit
[ -z "${QUICK:-}" ] && run "$P" -m scripts.validate_selection_slope

# Figures.
run "$P" -m scripts.fig_teaser
run "$P" -m scripts.make_paper_figures
run "$P" -m scripts.fig_forest
run "$P" -m scripts.fig_forest_perlang

if [ ${#FAILED[@]} -gt 0 ]; then
  printf 'FAILED: %s\n' "${FAILED[@]}"
  exit 1
fi
echo "All steps finished."
