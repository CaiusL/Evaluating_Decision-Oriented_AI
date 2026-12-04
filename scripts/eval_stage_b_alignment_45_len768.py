#!/usr/bin/env python3
"""Post-Hoc Paired Sensitivity Analysis: Stage-B Alignment-45 with max_length=768.

Evaluates Raw Qwen Base (Qwen/Qwen3.5-0.8B-Base) and M2 Ops Qwen LoRA
(models/m2_qwen3.5_0.8b_lora_s42) on the exact same 45 scenarios (seeds 3501..3505),
prompts, checkpoints, letter-logit scoring method, and pit-free contract
(pits_enabled=False, action_spec_hash=a65f275a8fff3740), changing ONLY
max_length from 512 to 768.

Preserves all original 512-token code, runners, and frozen outputs untouched.
Verifies on every call that:
  1. Zero tokens are truncated (untruncated_tokens == input_tokens < 768)
  2. Every option line and the closing instruction + "Answer:" cue survive intact.

Writes strictly to:
  - reports/alignment_supplement/stage_b_45_episodes_len768/<model>_3501_3505_len768.json
  - reports/alignment_supplement/stage_b_alignment_45_len768_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "decision_eval" / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(REPO_ROOT), str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_eval.paths import HF_CACHE_DIR, configure_bundled_hf_cache, resolve_local_model_path  # noqa: E402
from decision_eval.racing_contract import (  # noqa: E402
    SCHEMA_VERSION,
    action_spec_hash,
    generate_scenarios_for_seeds,
    render_obs_text,
)
from decision_eval.racing_rollouts import (  # noqa: E402
    DEFAULT_DRIVER,
    load_frozen_sim_assets,
    run_closed_loop_policy,
)
from decision_eval.runners import M2QwenLoRARunner, _softmax  # noqa: E402
from eval_stage_b_alignment_45 import (  # noqa: E402
    Q_MAP,
    SEEDS,
    load_existing_3501_3505,
    paired_compare_stratified,
    summarize_rows,
)

OUT_DIR = REPO_ROOT / "reports" / "alignment_supplement"
EP_512_DIR = OUT_DIR / "stage_b_45_episodes"
EP_768_DIR = OUT_DIR / "stage_b_45_episodes_len768"
MAX_LEN = 768
LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H")


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def verify_prompt_survival(
    tokenizer: Any,
    prompt: str,
    opts: list[str],
    descs: list[str],
    max_len: int,
) -> dict[str, Any]:
    """Check token length, truncation, option survival, and Answer: cue survival."""
    full_ids = tokenizer.encode(prompt, add_special_tokens=True)
    enc = tokenizer(prompt, truncation=True, max_length=max_len, return_tensors="pt")
    in_ids = enc["input_ids"][0].tolist()
    decoded = tokenizer.decode(in_ids, skip_special_tokens=False)

    opt_lines = [f"{LETTERS[i]}. {opts[i]} — {descs[i]}" for i in range(len(opts))]
    closing_cue = f"Select the single best option letter (A-{LETTERS[len(opts) - 1]}).\nAnswer:"

    all_opts_ok = all(line in decoded for line in opt_lines)
    cue_ok = closing_cue in decoded
    truncated = (len(full_ids) > max_len) or (len(in_ids) != len(full_ids))
    return {
        "enc": enc,
        "untruncated_tokens": len(full_ids),
        "input_tokens": len(in_ids),
        "truncated": truncated,
        "all_options_survived": all_opts_ok,
        "answer_cue_survived": cue_ok,
    }


class _PromptAuditMixin:
    def _init_audit(self) -> None:
        self.latencies_ms: list[float] = []
        self.truncated_calls = 0
        self.calls_by_kind: Counter[str] = Counter()
        self.tokens_by_kind: dict[str, list[int]] = {"build": [], "pace": [], "pit": []}
        self.all_options_survived = 0
        self.answer_cue_survived = 0
        self.total_audited_calls = 0

    def _record_audit(self, kind: str, chk: dict[str, Any]) -> None:
        self.total_audited_calls += 1
        self.calls_by_kind[kind] += 1
        self.tokens_by_kind.setdefault(kind, []).append(int(chk["untruncated_tokens"]))
        if chk["truncated"]:
            self.truncated_calls += 1
        if chk["all_options_survived"]:
            self.all_options_survived += 1
        if chk["answer_cue_survived"]:
            self.answer_cue_survived += 1

    def audit_summary(self) -> dict[str, Any]:
        tok_stats: dict[str, Any] = {}
        for k, vals in self.tokens_by_kind.items():
            if vals:
                tok_stats[k] = {
                    "calls": len(vals),
                    "min_tokens": min(vals),
                    "max_tokens": max(vals),
                }
        return {
            "max_length": MAX_LEN,
            "total_calls": self.total_audited_calls,
            "truncated_calls": self.truncated_calls,
            "all_options_survived_calls": self.all_options_survived,
            "answer_cue_survived_calls": self.answer_cue_survived,
            "tokens_by_kind": tok_stats,
        }


class M2QwenOpsLen768Adapter(_PromptAuditMixin):
    def __init__(self, ckpt_dir: Path) -> None:
        self.runner = M2QwenLoRARunner(ckpt_dir, device="cpu")
        self._init_audit()

    def decide(self, kind: str, obs: dict[str, Any], opts: list[str], descs: list[str]) -> tuple[str | None, bool, float]:
        st = render_obs_text(obs, include_contract=True)
        prompt = self.runner.format_prompt(st, Q_MAP[kind], opts, descs)
        chk = verify_prompt_survival(self.runner.tokenizer, prompt, opts, descs, MAX_LEN)
        self._record_audit(kind, chk)
        res = self.runner.score_decision(st, Q_MAP[kind], opts, descs, max_len=MAX_LEN)
        self.latencies_ms.append(float(res["latency_ms"]))
        return res["choice"], bool(res["parse_ok"]), float(res["confidence"])


class RawQwenBaseLen768Adapter(_PromptAuditMixin):
    EXPECTED_LETTER_IDS = [357, 417, 351, 414, 458]

    def __init__(self) -> None:
        configure_bundled_hf_cache()
        self.base_model_id = "Qwen/Qwen3.5-0.8B-Base"
        resolved = resolve_local_model_path(self.base_model_id)
        cache_kw: dict[str, Any] = {"cache_dir": str(HF_CACHE_DIR)} if HF_CACHE_DIR.is_dir() else {}
        self.tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True, local_files_only=True, **cache_kw)
        resolved_ids: list[int] = []
        for ch in LETTERS[: len(self.EXPECTED_LETTER_IDS)]:
            t_sp = self.tokenizer.encode(f" {ch}", add_special_tokens=False)
            t_pl = self.tokenizer.encode(ch, add_special_tokens=False)
            resolved_ids.append(int(t_sp[0]) if len(t_sp) == 1 else int(t_pl[0]))
        if resolved_ids != self.EXPECTED_LETTER_IDS:
            raise ValueError(f"Raw Qwen letter_ids {resolved_ids} != {self.EXPECTED_LETTER_IDS}")
        self.letter_ids = resolved_ids
        self.lid_tensor = torch.tensor(self.letter_ids, dtype=torch.long)
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved, dtype=torch.float32, trust_remote_code=True, local_files_only=True, **cache_kw
        )
        self.model.eval()
        self._init_audit()

    def _format_prompt(self, state: str, question: str, options: list[str], descs: list[str]) -> str:
        opt_lines = [f"{LETTERS[i]}. {options[i]} — {descs[i]}" for i in range(len(options))]
        return (
            f"Context:\n{state}\n\n"
            f"Question: {question}\n\n"
            f"Options:\n" + "\n".join(opt_lines) + "\n\n"
            f"Select the single best option letter (A-{LETTERS[len(options) - 1]}).\nAnswer:"
        )

    @torch.inference_mode()
    def decide(self, kind: str, obs: dict[str, Any], opts: list[str], descs: list[str]) -> tuple[str | None, bool, float]:
        st = render_obs_text(obs, include_contract=True)
        prompt = self._format_prompt(st, Q_MAP[kind], opts, descs)
        chk = verify_prompt_survival(self.tokenizer, prompt, opts, descs, MAX_LEN)
        self._record_audit(kind, chk)
        enc = chk["enc"]
        t0 = time.perf_counter()
        out_logits = self.model(**enc).logits[0, -1, self.lid_tensor[: len(opts)]].float().cpu().tolist()
        self.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs = _softmax([float(x) for x in out_logits])
        best_idx = max(range(len(opts)), key=lambda i: probs[i])
        return opts[best_idx], True, float(probs[best_idx])


def compare_512_vs_768(rows_512: list[dict[str, Any]], rows_768: list[dict[str, Any]]) -> dict[str, Any]:
    paired = paired_compare_stratified(rows_512, rows_768)
    po = paired["paired_outcomes"]
    only_768 = po["rescue"]
    only_512 = po["regression"]
    p_mcnemar = round(exact_mcnemar_two_sided(only_768, only_512), 6)

    build_same = sum(1 for a, b in zip(rows_512, rows_768) if a["chosen_build"] == b["chosen_build"])
    mode_seq_same = sum(1 for a, b in zip(rows_512, rows_768) if a["mode_history"] == b["mode_history"])
    lap1_same = sum(
        1 for a, b in zip(rows_512, rows_768)
        if a["mode_history"] and b["mode_history"] and a["mode_history"][0] == b["mode_history"][0]
    )
    lap1_transitions = Counter(
        f"{a['mode_history'][0]}->{b['mode_history'][0]}"
        for a, b in zip(rows_512, rows_768)
        if a["mode_history"] and b["mode_history"]
    )
    discordant_scenarios = [
        {
            "scenario_id": a["scenario_id"],
            "track": a["track"],
            "weather_regime": a["weather_regime"],
            "fin_512": bool(a["finished"]),
            "fin_768": bool(b["finished"]),
            "time_512": a.get("finish_time_s"),
            "time_768": b.get("finish_time_s"),
            "build_512": a["chosen_build"],
            "build_768": b["chosen_build"],
            "modes_512": a["mode_history"],
            "modes_768": b["mode_history"],
        }
        for a, b in zip(rows_512, rows_768)
        if bool(a["finished"]) != bool(b["finished"])
    ]
    return {
        "both_finish": po["both_finish"],
        "only_768_finish": only_768,
        "only_512_finish": only_512,
        "both_fail": po["both_fail"],
        "mcnemar_two_sided_p": p_mcnemar,
        "completion_diff_pp_768_minus_512": paired["completion_diff_pp"],
        "comp_ci95_2sided_pp": paired["comp_ci95_2sided_pp"],
        "common_finishers_n": paired["common_finishers_n"],
        "mean_paired_delta_s_768_minus_512": paired["mean_paired_delta_s"],
        "median_paired_delta_s_768_minus_512": paired["median_paired_delta_s"],
        "time_ci95_2sided_s": paired["time_ci95_2sided_s"],
        "build_identical_scenarios": build_same,
        "mode_history_identical_scenarios": mode_seq_same,
        "lap1_pace_identical_scenarios": lap1_same,
        "lap1_pace_transitions": dict(lap1_transitions),
        "discordant_completion_scenarios": discordant_scenarios,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["raw_qwen_base", "m2_qwen_ops_lora"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    EP_768_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    scenarios = sorted(generate_scenarios_for_seeds(SEEDS), key=lambda s: s["scenario_id"])
    expected_sids = [s["scenario_id"] for s in scenarios]
    assert len(scenarios) == 45

    if not args.assemble_only:
        driver_model, obs_mean, obs_std, is_residual, cfg, builds = load_frozen_sim_assets(device=device)
        for mname in args.models:
            t0 = time.perf_counter()
            print(f"\n[Len-768 Sensitivity] Initializing {mname} (max_length={MAX_LEN})...", flush=True)
            if mname == "raw_qwen_base":
                adapter: _PromptAuditMixin = RawQwenBaseLen768Adapter()
            elif mname == "m2_qwen_ops_lora":
                adapter = M2QwenOpsLen768Adapter(REPO_ROOT / "models" / "m2_qwen3.5_0.8b_lora_s42")
            else:
                raise ValueError(f"Unsupported model for len768 sensitivity: {mname}")

            rows = run_closed_loop_policy(
                scenarios, adapter.decide, driver_model, obs_mean, obs_std, is_residual, cfg, builds, device, pits_enabled=False
            )
            rows.sort(key=lambda r: r["scenario_id"])
            assert [r["scenario_id"] for r in rows] == expected_sids
            wall_s = round(time.perf_counter() - t0, 1)

            audit = adapter.audit_summary()
            assert audit["truncated_calls"] == 0, f"Unexpected truncation at max_length={MAX_LEN}: {audit}"
            assert audit["all_options_survived_calls"] == audit["total_calls"], f"Option survival failure: {audit}"
            assert audit["answer_cue_survived_calls"] == audit["total_calls"], f"Answer cue survival failure: {audit}"

            meta = {
                "wall_s": wall_s,
                "decision_calls_measured": len(adapter.latencies_ms),
                "latency_p50_ms": round(float(np.percentile(adapter.latencies_ms, 50)), 2) if adapter.latencies_ms else None,
                "latency_p95_ms": round(float(np.percentile(adapter.latencies_ms, 95)), 2) if adapter.latencies_ms else None,
                **audit,
            }
            ep_file = EP_768_DIR / f"{mname}_3501_3505_len768.json"
            ep_file.write_text(json.dumps({"model": mname, "meta": meta, "episodes": rows}, indent=2) + "\n", encoding="utf-8")
            s = summarize_rows(rows)
            print(
                f"  [DONE] {mname:18s} (len=768) | fin={s['finishes']}/45 ({s['completion_rate_pct']}%) | "
                f"mean={s['mean_time_finishers_s']}s | trunc={audit['truncated_calls']}/{audit['total_calls']} | "
                f"opts_ok={audit['all_options_survived_calls']}/{audit['total_calls']} | "
                f"cue_ok={audit['answer_cue_survived_calls']}/{audit['total_calls']} | wall={wall_s}s",
                flush=True,
            )

    # Assemble paired summary whenever both 768 episode files exist
    target_models = ["raw_qwen_base", "m2_qwen_ops_lora"]
    if not all((EP_768_DIR / f"{m}_3501_3505_len768.json").is_file() for m in target_models):
        print("[Len-768 Sensitivity] Waiting for both model episode files before assembling summary.", flush=True)
        return

    driver_rows = load_existing_3501_3505("driver_only")
    track_rows = load_existing_3501_3505("track_rule")

    results: dict[str, Any] = {}
    ep_768_map: dict[str, list[dict[str, Any]]] = {}
    for m in target_models:
        blob_512 = json.loads((EP_512_DIR / f"{m}_3501_3505.json").read_text(encoding="utf-8"))
        blob_768 = json.loads((EP_768_DIR / f"{m}_3501_3505_len768.json").read_text(encoding="utf-8"))
        rows_512 = sorted(blob_512["episodes"], key=lambda r: r["scenario_id"])
        rows_768 = sorted(blob_768["episodes"], key=lambda r: r["scenario_id"])
        assert [r["scenario_id"] for r in rows_512] == expected_sids
        assert [r["scenario_id"] for r in rows_768] == expected_sids
        ep_768_map[m] = rows_768
        results[m] = {
            "meta_512": blob_512["meta"],
            "meta_768": blob_768["meta"],
            "summary_512": summarize_rows(rows_512),
            "summary_768": summarize_rows(rows_768),
            "paired_768_vs_512": compare_512_vs_768(rows_512, rows_768),
            "len768_vs_driver_only": paired_compare_stratified(driver_rows, rows_768),
            "len768_vs_track_rule": paired_compare_stratified(track_rows, rows_768),
        }

    ops_vs_raw_768 = paired_compare_stratified(ep_768_map["raw_qwen_base"], ep_768_map["m2_qwen_ops_lora"])
    summary = {
        "protocol": "Post_Hoc_Stage_B_Alignment_45_Qwen_MaxLength_768_Sensitivity",
        "label": (
            "Post-hoc paired sensitivity analysis comparing max_length=768 vs frozen primary max_length=512 "
            "for Raw Qwen Base and M2 Ops Qwen LoRA on seeds 3501..3505 (N=45, pits_enabled=False)."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION,
        "action_spec_hash": action_spec_hash(),
        "driver_weights": str(DEFAULT_DRIVER.name),
        "pits_enabled": False,
        "seeds": SEEDS,
        "n_scenarios": 45,
        "max_length_primary": 512,
        "max_length_sensitivity": MAX_LEN,
        "total_wall_s": round(time.perf_counter() - t_all0, 1),
        "models": results,
        "m2_ops_vs_raw_base_at_768": ops_vs_raw_768,
    }
    out_summary = OUT_DIR / "stage_b_alignment_45_len768_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved post-hoc len=768 sensitivity summary -> {out_summary}", flush=True)
    for m in target_models:
        c = results[m]["paired_768_vs_512"]
        s5 = results[m]["summary_512"]
        s7 = results[m]["summary_768"]
        print(
            f"  {m:18s}: 512={s5['finishes']}/45 -> 768={s7['finishes']}/45 | "
            f"both_fin={c['both_finish']} only_768={c['only_768_finish']} only_512={c['only_512_finish']} both_fail={c['both_fail']} "
            f"(p={c['mcnemar_two_sided_p']}) | dt={c['mean_paired_delta_s_768_minus_512']}s {c['time_ci95_2sided_s']} | "
            f"build_same={c['build_identical_scenarios']}/45 mode_seq_same={c['mode_history_identical_scenarios']}/45 lap1_same={c['lap1_pace_identical_scenarios']}/45",
            flush=True,
        )


if __name__ == "__main__":
    main()
