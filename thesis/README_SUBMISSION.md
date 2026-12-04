# Submission & Version-Identity Guide — Evaluating Decision-Oriented AI (Self-JEV)

**Course:** COMP7608 Large Language Models — Group 19  
**Authors:** Lok Wang Yi (3036067420) · Lee Ka Chun (3036841175)

## 1. Repository Scope & Evidence Cutoff
- **Code & Evidence Companion.** This public repository hosts the evaluation codebase, simulators, analysis scripts, notebooks, data splits, frozen audit outputs, and generated Figure 1 (`thesis/figures/completion_by_time_curves.png`). The full written technical report PDF and LaTeX source are submitted separately in the private course submission archive and intentionally omitted from this public repository.
- **Evidence cutoff.** The December 3, 2026 revision uses the experiments frozen through November 28 plus a post-hoc `max_length=768` paired sensitivity analysis on the frozen Study 2 Qwen checkpoints (`Raw Qwen Base` and `M2 Ops Qwen LoRA`) keeping the original `max_length=512` runs primary. It compares training against the parent checkpoint, learned policies against matched racing controls, and three history prompts within each fixed-weight model. The later live-replay feedback cycles are outside this submission.

## 2. Code and checkpoint provenance
- **Simulator (`RaceEnv`, untouched since Nov 24):** `self_jev/sim/env.py`, `physics.py`, `track.py`, `weather.py`, `calibrated_params.json`, above frozen 30 Hz RL driver `models/jev_rl_v7.mapdata.npz` (bundled inside `decision_eval/bundles/simulator_bundle.zip` at `models/jev_rl_v7.mapdata.npz`).
- **Scoring & Contract:** `decision_eval/src/decision_eval/runners.py` (`M2QwenLoRARunner`), `decision_eval/src/decision_eval/racing_contract.py` (`action_spec_hash = a65f275a8fff3740`).
- **Qwen Runner Interface Fidelity:** The included primary Qwen runner (`M2QwenLoRARunner`), `scripts/eval_stage_b_alignment_45.py`, and `scripts/train_racing_v1_students.py` **preserve the exact original `max_length=512` right-truncation interface** that produced the reported primary results (no silent post-hoc repair). The separate post-hoc `max_length=768` sensitivity check lives in `scripts/eval_stage_b_alignment_45_len768.py`.
- **Study 1 interfaces.** The early `qwen-0.8b-ll` scorer in `scripts/serve_decision_api.py` uses the mean log likelihood of the candidate text. The later letter-based scorer uses a single token per choice. For Study 1B, `reports/m2_v5/m2_v5_train_summary.json` records the completed FP32 BGE run. The included training script and notebook describe an earlier mixed-precision configuration. Use the frozen predictions and summaries to audit the reported BGE results.

## 3. Frozen Raw Outputs & Analysis Scripts
- **Study 1A (exploratory v2, 244 items).** `reports/full_benchmark_v2/benchmark_summary.json`, `reports/full_benchmark_v2/benchmark_raw.jsonl`, and `reports/full_benchmark/benchmark_raw_self_jev_minilm_packed.jsonl`. In `scripts/benchmark_metrics.py`, the archived cascade uses confidence quantiles from the scored panel because the raw run contains only test predictions. The earlier planning guides describe the originally proposed calibration split.
- **Study 1B (M2 V5, N=600):** `reports/m2_v5/m2_v5_holdout_report.json`, `reports/M2_V5_FINAL_CLOSED_REPORT.md`, `reports/alignment_supplement/minilm_holdout_600_supplement.json`, `data/teacher/split_manifest.json`, `data/holdout/holdout_manifest.json`; scripts `scripts/train_m2_v5_students.py`, `scripts/eval_m2_v5_holdout.py`, `scripts/eval_minilm_holdout_600_supplement.py`.
- **Study 2 (Closed-Loop Racing, Post-Hoc Align-45, & Len-768 Sensitivity):** `reports/race_engineer_v2_summary.json`, `reports/racing_engineer_v1/closed_loop_eval_summary.json`, `training_summary.json`, `qwen_colab_training_summary.json`, `thesis_analysis_v1.json`, `milestone1_diagnostics.json`, per-race worker records in `reports/racing_engineer_v1/_tmp_eval_workers/` (enabling direct regeneration of Figure 1), `reports/alignment_supplement/stage_b_alignment_45_summary.json`, `frontier_stage_b_45_calls.jsonl`, `reports/alignment_supplement/stage_b_alignment_45_len768_summary.json`, `reports/alignment_supplement/stage_b_45_episodes_len768/`, `configs/racing_engineer_v1.yaml`; scripts `scripts/train_racing_v1_students.py`, `scripts/eval_racing_v1_closed_loop.py`, `scripts/eval_stage_b_alignment_45.py`, `scripts/eval_stage_b_alignment_45_len768.py`, `scripts/analyze_racing_v1_thesis.py`.
- **Study 2B (overtaking, 23 sources and 46 runs).** In `reports/study2b/`, use `source_partitions.json` for the splits, `phase0_audit_report.json` for label construction, and `phase1_frozen_pilot_report.json` with `phase1_frozen_pilot_records.jsonl` for the selector results. The companion controller validation is in `reports/race_release/`: `wake_validation_step6_report.json`, `phase3_continuous_4lap_report.json`, and `pre_upload_audit_v26_report.json` (reconciled phase 3–5 counts).
- **Study 3 (Feedback F1 v2, N=45):** `reports/feedback_f1_v2_summary.json`, `reports/F1_V2_CLOSED_FINAL_REPORT.md`; script `scripts/eval_feedback_f1_v2.py`.

## 4. Separate November 27 Companion Simulator Update (Outside Studies 1–3)
The multi-car section cites the archived guided four-lap replay error of 2.16 s. A separate November 27 calibration of the four-wheel companion engine produced a mean error of 1.91 s across 16 winner traces. The single-car studies use the bicycle simulator `RaceEnv` with its own calibrated parameters and frozen driver. The four-wheel controller and decision-layer pilot use the evidence listed under Study 2B.

## 5. Viewing Cached Results vs. Rerunning Experiments
- **View all saved results & live replays in Eval Studio (read-only; runs NO training, NO model inference, and NO cloud API calls):**
  ```bash
  python3 decision_eval/cli/serve.py --port 8008
  ```
  Then open the local Eval Studio page on port 8008 in your browser to inspect all four tabs (**Offline Benchmark**, **Racing Evaluation / Post-Hoc Alignment-45**, **Feedback Study**, and **Demo** replays).
- **Regenerate Figure 1 directly from the bundled per-race records:**
  ```bash
  python3 scripts/analyze_racing_v1_thesis.py
  ```
- **Re-running model inference or training** (requires local weights, HuggingFace cache, or cloud API credentials, which are excluded from submission archives) uses `scripts/eval_racing_v1_closed_loop.py`, `scripts/eval_stage_b_alignment_45.py`, `scripts/eval_stage_b_alignment_45_len768.py`, `scripts/eval_feedback_f1_v2.py`, and the Colab notebooks (`Train_M2_V5_Two_Students_Colab.ipynb`, `Train_Racing_V1_Qwen_Colab.ipynb`).
