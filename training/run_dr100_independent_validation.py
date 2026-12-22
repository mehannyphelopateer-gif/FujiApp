"""Verify true-linear held-out inputs and score the frozen routed DR100 system.

Only the exact authorized 20-case dr100Eval snapshot is read. All per-case
metadata and scores remain local; committed reports contain aggregates.
"""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import run_dr100_support_study as R
import neutral_wb_study_data as D
import fjlrg_v2 as V
from fjlrg import load_fjlrg_linear
from target_tiff import load_xraw_target_linear_matching
from provia_color_pilot import dev_metrics
from model import compute_luma_guide
from diagnose_signed_errors import band_stats
from run_round11_drconditioning import frame_signed, load_model_from_ckpt


CODE = Path(__file__).resolve()
CAPTURE = P.DIAG / "dr100-independent-input-capture-plan.json"
INPUT_PROOF = P.DIAG / "dr100-independent-input-verification.json"
SCORE_PLAN = P.DIAG / "dr100-independent-score-plan.json"
REPORT = P.DIAG / "dr100-independent-validation-result.json"
VERIFY = P.DIAG / "dr100-independent-validation-verification.json"
PRIVATE_INPUT_PROOF = P.OUTPUT / "input-verification.json"
DETAILS = P.OUTPUT / "score-details.json"
METRICS = ("mean_dE00", "p95_dE00", "linear_l1_unclamped")


def mean(values):
    values = list(values)
    S.need(bool(values) and all(type(v) in (int, float) and math.isfinite(v) for v in values), "Missing or nonfinite metric")
    return math.fsum(values) / len(values)


def metadata():
    plan = P.load_plan(S.sha(P.PLAN))
    ready = S.read_committed(P.READINESS)
    capture = S.read_committed(CAPTURE)
    qualified = S.read_json(P.QUALIFIED, ready["local_qualified_manifest_sha256"])[0]
    S.need(ready["ready_for_input_capture"] and ready["source_policy_counts"] == {"G": 20}
           and capture["local_qualified_manifest_sha256"] == ready["local_qualified_manifest_sha256"]
           and capture["validation_plan_sha256"] == ready["plan_sha256"] == S.sha(P.PLAN)
           and capture["readiness_sha256"] == S.sha(P.READINESS)
           and qualified["all_references_and_source_policies_qualified"] and len(qualified["rows"]) == 20,
           "Readiness and frozen G-only source scope differ")
    for rel, digest in capture["bindings"].items():
        S.need(S.sha(P.ROOT / rel) == digest, "Capture code or WASM binding changed")
    return plan, capture, qualified


def input_folder(row):
    return P.OUTPUT / "inputs" / row["case_id"]


def validate_case_input(row, qualified, capture_sha):
    folder = input_folder(row)
    seal = P.read(folder / "seal.json")
    S.need(seal["case_id"] == row["case_id"] and seal["source_sha256"] == row["raf_sha256"]
           and seal["capture_plan_sha256"] == capture_sha and set(seal["arms"]) == {"G", "R"}, "Input seal differs")
    arrays = []
    for arm in ("G", "R"):
        info = seal["arms"][arm]
        path = folder / f"{arm}.fjlrg"
        side = V.sidecar_path(path)
        strips = folder / f"{arm}-strips.u16le"
        S.need(S.sha(path) == info["sha256"] and S.sha(side) == info["sidecar_sha256"]
               and S.sha(strips) == info["strips_sha256"], "Stored held-out artefact changed")
        decoded = V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT, expected_source_sha256=row["raf_sha256"],
                                  expected_wasm_sha256=qualified["wasm_sha256"])
        p = decoded.provenance
        S.need(p["source_wb_mode"] == row["source_wb_mode"] and p["source_kelvin"] == row["source_kelvin"]
               and p["source_wb_fine_tune_raw"] == [0, 0] and p["capture_dynamic_range"] == 100
               and p["capture_dynamic_range_source"] == qualified["capture_DR_annotation"]
               and p["wb_source"]["levels_rgbg"] == row["cam_mul"] and p["options_json"] == info["options_json"]
               and p["declared_options"] == row["options"] and p["decoded_native_size"] == info["native_size"], "Held-out G provenance differs")
        width, height = info["native_size"]
        strip_rows = list(range(64, height, 128))
        S.need(info["native_channels"] == width * height * 3 and info["stripRows"] == strip_rows
               and strips.stat().st_size == len(strip_rows) * width * 3 * 2
               and [decoded.width, decoded.height] == row["legacy_input"]["working_wh"], "Native geometry or strip coverage differs")
        digest = sha256(decoded.rgb_uint16.astype("<u2", copy=False).tobytes()).hexdigest()
        S.need(digest == info["working_payload_sha256"], "Working RGB bytes differ")
        arrays.append(decoded.rgb_uint16)
    for key in ("sha256", "sidecar_sha256", "strips_sha256", "native_sha256", "working_payload_sha256", "native_size", "options_json"):
        S.need(seal["arms"]["G"][key] == seal["arms"]["R"][key], "Independent repeat differs")
    S.need(np.array_equal(arrays[0], arrays[1]) and S.sha(P.ROOT / row["path"]) == row["raf_sha256"], "Source or repeat bytes changed")
    return {"case_id": row["case_id"], "seal_sha256": S.sha(folder / "seal.json"),
            "G_sha256": seal["arms"]["G"]["sha256"], "G_sidecar_sha256": seal["arms"]["G"]["sidecar_sha256"],
            "browser_native_repeat_sha256": seal["arms"]["G"]["native_sha256"]}


def verify_inputs():
    _, _, qualified = metadata()
    S.need(not INPUT_PROOF.exists() and not PRIVATE_INPUT_PROOF.exists(), "Input verification already exists")
    capture_sha = S.sha(CAPTURE)
    rows = []
    for index, row in enumerate(qualified["rows"], 1):
        rows.append(validate_case_input(row, qualified, capture_sha))
        print("INDEPENDENT_INPUT_VERIFIED", index, 20, flush=True)
    S.write_once(PRIVATE_INPUT_PROOF, {"capture_plan_sha256": capture_sha, "rows": rows})
    S.write_once(INPUT_PROOF, {"schema": "dr100-independent-input-verification-v1", "verified": True,
                              "capture_plan_sha256": capture_sha, "local_manifest_sha256": S.sha(P.QUALIFIED),
                              "local_input_proof_sha256": S.sha(PRIVATE_INPUT_PROOF), "source_count": len(rows),
                              "exact_independent_repeats": len(rows), "source_policy_counts": {"G": 20},
                              "scope": "Independently verified stored codec, sidecars, native strips and working RGB. Full native hashes are browser-reported. No target pixel scoring."})
    print("INDEPENDENT_INPUT_PROOF", S.sha(INPUT_PROOF), flush=True)


def score_spec(qualified):
    inputs = S.read_committed(INPUT_PROOF)
    S.need(inputs["verified"] and inputs["source_count"] == inputs["exact_independent_repeats"] == 20
           and inputs["capture_plan_sha256"] == S.sha(CAPTURE) and inputs["local_manifest_sha256"] == S.sha(P.QUALIFIED)
           and inputs["local_input_proof_sha256"] == S.sha(PRIVATE_INPUT_PROOF), "Input proof differs")
    route = S.read_committed(P.ROUTE_PLAN)
    paths = [CODE, P.PLAN, P.READINESS, CAPTURE, INPUT_PROOF, P.ROUTE_PLAN, P.ROUTE_VERIFY, R.EXECUTION]
    paths.extend(P.ROOT / "training" / name for name in ("prepare_dr100_independent_validation.py", "prepare_dr100_support_study.py", "run_dr100_support_study.py",
                                                        "neutral_wb_study_data.py", "model.py", "matched_gamma_data.py", "provia_color_pilot.py",
                                                        "color_metrics.py", "target_tiff.py", "fjlrg_v2.py", "fjlrg.py", "diagnose_signed_errors.py", "run_round11_drconditioning.py"))
    canaries = []
    for iso in (125, 1600):
        candidates = [row for row in qualified["rows"] if row["iso"] == iso]
        S.need(len(candidates) == 10, "ISO coverage differs")
        canaries.append(min(candidates, key=lambda row: S.digest(["dr100-independent-canary-v1", row["raf_sha256"]]))["case_id"])
    return {"schema": "dr100-independent-score-plan-v1", "validation_plan_sha256": S.sha(P.PLAN),
            "local_input_proof_sha256": S.sha(PRIVATE_INPUT_PROOF), "bindings": {S.relative(path): S.sha(path) for path in paths},
            "endpoint_fingerprints": route["endpoints"], "selected_incumbent_sha256": D.R11_SHA,
            "device": "cpu", "cpu_threads": route["cpu_threads"], "canary_case_ids": canaries,
            "canary_tolerances": route["metric_tolerances"], "archived_incumbent_L1_reproduction_limit": 5e-4,
            "archive_tolerance_basis": "Previously frozen Round 11 5e-4 per-value browser parity tolerance also bounds mean absolute linear-RGB error change. Actual CPU vs archived MPS differences are recorded.",
            "scope": "All 20 identity-WB cases, current R11 incumbent and same-seed supported G routes for all three seeds. Fixed acquisition targets and original working grid. No treated cases present."}


def load_score_plan(expected, qualified):
    plan = S.read_committed(SCORE_PLAN, expected)
    S.need(plan == score_spec(qualified), "Scoring plan binding differs")
    torch.set_num_threads(plan["cpu_threads"])
    return plan


def load_models(plan):
    device = torch.device("cpu")
    execution = S.read_committed(R.EXECUTION)
    support = S.read_committed(S.PLAN, execution["design_sha256"])
    scope = SimpleNamespace(plan=support, design_sha=execution["design_sha256"], readiness_sha=execution["pair_readiness_sha256"])
    S.need(S.sha(D.R11_PATH) == plan["selected_incumbent_sha256"], "Selected incumbent changed")
    incumbent, config, conditioned = load_model_from_ckpt(D.R11_PATH.name, device)
    S.need(conditioned, "Incumbent capture-DR condition missing")
    models = {}
    for seed in S.SEEDS:
        ckpt, digest = R.endpoint(scope, S.sha(R.EXECUTION), seed, "G")
        S.need(digest == plan["endpoint_fingerprints"][f"{seed}/G"], "Frozen routed endpoint changed")
        model = D.initialise(support, seed, device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        models[seed] = model
    return incumbent, config, models, support


def tensors(row, qualified, proof):
    info = proof[row["case_id"]]
    folder = input_folder(row)
    path = folder / "G.fjlrg"
    S.need(S.sha(folder / "seal.json") == info["seal_sha256"] and S.sha(path) == info["G_sha256"]
           and S.sha(V.sidecar_path(path)) == info["G_sidecar_sha256"], "Verified G input changed")
    frame = V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT, expected_source_sha256=row["raf_sha256"], expected_wasm_sha256=qualified["wasm_sha256"])
    source = frame.to_unit_float32()
    legacy_path = P.CAL / row["shoot"] / "browser-phase4-dr100eval-linear.fjlrg"
    S.need(S.sha(legacy_path) == row["legacy_input"]["sha256"], "Incumbent input changed")
    legacy, width, height = load_fjlrg_linear(legacy_path)
    target_path = P.ROOT / row["target"]["file"]
    S.need(S.sha(target_path) == row["target"]["sha256"], "Acquisition TIFF changed")
    target = load_xraw_target_linear_matching(target_path, width, height)
    cache = P.CAL / "phase4-dr100eval-target-cache" / f"{row['shoot']}.npy"
    cache_info = P.read(cache.with_suffix(".json"))
    S.need(cache_info["target_tiff_sha256"] == row["target"]["sha256"] and cache_info["cache_sha256"] == S.sha(cache)
           and cache_info["shape"] == list(target.shape), "Original target cache binding differs")
    cached = np.load(cache, allow_pickle=False)
    S.need(np.array_equal(cached, target), "Freshly reconstructed reference differs from original evaluated target")
    S.need(source.shape == legacy.shape == target.shape and all(a.dtype == np.float32 and np.isfinite(a).all() for a in (source, legacy, target)), "Evaluation pair differs")
    S.need(S.sha(target_path) == row["target"]["sha256"], "Acquisition TIFF changed during read")
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).unsqueeze(0)
    return tensor(source), tensor(legacy), tensor(target)


def measurements(prediction, target, source):
    S.need(bool(torch.isfinite(prediction).all()), "Nonfinite prediction")
    values = dev_metrics(prediction, target)
    luma = lambda a: compute_luma_guide(a, "rec709").squeeze().cpu().numpy()
    rgb = lambda a: a.squeeze(0).permute(1, 2, 0).cpu().numpy()
    stats = band_stats(luma(prediction), luma(target), luma(source), rgb(prediction), rgb(target))
    fraction = stats["mid"]["pixel_fraction"]
    return {**{key: values[key] for key in METRICS}, "mid_pixel_fraction": fraction,
            "mid_signed": stats["mid"].get("signed_linear_error") if fraction >= 0.05 else None,
            "frame_signed": frame_signed(stats)}


def score_case(row, qualified, proof, models, archived, spec):
    incumbent, config, candidates, support = models
    S.need(archived[row["name"]]["input_sha256"] == row["legacy_input"]["sha256"]
           and archived[row["name"]]["target_tiff_sha256"] == row["target"]["sha256"], "Incumbent archive pair differs")
    source, legacy, target = tensors(row, qualified, proof)
    condition = torch.zeros(1, dtype=torch.float32)
    with torch.no_grad():
        old_pred, _ = incumbent.predict_and_apply(legacy, config["low_res"], config.get("luma_mode", "rec709"), condition=condition)
        old = measurements(old_pred, target, legacy)
        archived_gap = abs(old["linear_l1_unclamped"] - archived[row["name"]]["models"]["r11-s42"]["model_l1"])
        S.need(archived_gap <= spec["archived_incumbent_L1_reproduction_limit"], "Incumbent reproduction differs from archived score")
        identity = measurements(source, target, source)
        values = {str(seed): measurements(D.forward(model, support, source, condition, torch.device("cpu")), target, source)
                  for seed, model in candidates.items()}
    return {"case_id": row["case_id"], "iso": row["iso"], "kind": row["kind"], "incumbent": old,
            "incumbent_archived_l1_abs_gap": archived_gap, "as_shot_identity": identity, "routed": values}


def summarize(rows, plan):
    S.need(len(rows) == 20 and len({r["case_id"] for r in rows}) == 20 and all(r["kind"] == "G" for r in rows), "Independent score coverage differs")
    rules = plan["numeric_screen"]
    groups = {"all": rows, "low_iso": [r for r in rows if r["iso"] <= rules["low_iso_max"]],
              "high_iso": [r for r in rows if r["iso"] >= rules["high_iso_min"]]}
    S.need(len(groups["low_iso"]) == rules["expected_low_iso"] and len(groups["high_iso"]) == rules["expected_high_iso"], "ISO scope differs")

    def group_summary(group, selector):
        values = [selector(row) for row in group]
        mids = [v["mid_signed"] for v in values if v["mid_signed"] is not None]
        return {"count": len(group), "mean_delta_e00": mean(v["mean_dE00"] for v in values), "mean_p95_delta_e00": mean(v["p95_dE00"] for v in values),
                "mean_linear_l1": mean(v["linear_l1_unclamped"] for v in values), "mid_measurable_count": len(mids),
                "mean_mid_signed": mean(mids) if mids else None, "mean_abs_scene_mid_signed": mean(abs(v) for v in mids) if mids else None,
                "max_abs_frame_signed": max(abs(v["frame_signed"]) for v in values)}

    incumbent = {key: group_summary(group, lambda r: r["incumbent"]) for key, group in groups.items()}
    identity = {key: group_summary(group, lambda r: r["as_shot_identity"]) for key, group in groups.items()}
    seeds = {}
    for seed in S.SEEDS:
        key = str(seed)
        values = {name: group_summary(group, lambda r: r["routed"][key]) for name, group in groups.items()}
        all_values, high = values["all"], values["high_iso"]
        coverage = all_values["mid_measurable_count"] >= rules["min_measurable_all"] and all(values[name]["mid_measurable_count"] >= rules["min_measurable_per_iso"] for name in ("low_iso", "high_iso"))
        mid_ok = lambda v: v["mean_mid_signed"] is not None and abs(v["mean_mid_signed"]) <= rules["mid_signed_abs"] and v["mean_abs_scene_mid_signed"] <= rules["mid_mean_abs"]
        regressed = sum(row["routed"][key]["linear_l1_unclamped"] > row["as_shot_identity"]["linear_l1_unclamped"] for row in rows)
        checks = {"midtone_coverage": coverage, "overall_mid_signed_and_absolute": coverage and mid_ok(all_values),
                  "zero_regression_vs_true_linear_as_shot_identity": regressed == 0,
                  "mean_linear_l1_below_incumbent": all_values["mean_linear_l1"] < incumbent["all"]["mean_linear_l1"],
                  "mean_color_error_below_incumbent": all_values["mean_delta_e00"] < incumbent["all"]["mean_delta_e00"],
                  "high_iso_midtone_and_all_scene_frame_error": coverage and mid_ok(high) and all_values["max_abs_frame_signed"] <= rules["frame_signed"]}
        seeds[key] = {"groups": values, "regressions_vs_as_shot_identity": regressed,
                      "scenes_worse_than_incumbent_in_mean_delta_e00": sum(row["routed"][key]["mean_dE00"] > row["incumbent"]["mean_dE00"] for row in rows),
                      "checks": checks, "numeric_passed": all(checks.values())}
    return {"incumbent": incumbent, "true_linear_as_shot_identity": identity, "per_seed": seeds,
            "all_three_seeds_numeric_passed": all(row["numeric_passed"] for row in seeds.values()),
            "max_incumbent_archived_l1_abs_gap": max(row["incumbent_archived_l1_abs_gap"] for row in rows),
            "identity_routing_delta_vs_supported_G": 0.0, "treated_branch_coverage": 0,
            "full_routing_acceptance": "incomplete: no independently measured treated WB cases and incomplete separate final-held-out reference set"}


def score(plan, spec, qualified, expected):
    S.need(not DETAILS.exists() and not REPORT.exists(), "Independent score already exists")
    proof = {r["case_id"]: r for r in P.read(PRIVATE_INPUT_PROOF)["rows"]}
    archived = S.read_committed(P.INCUMBENT)["per_scene"]
    models = load_models(spec)
    rows = []
    for index, row in enumerate(qualified["rows"], 1):
        rows.append(score_case(row, qualified, proof, models, archived, spec))
        print("INDEPENDENT_CASE_SCORED", index, 20, flush=True)
    S.write_once(DETAILS, {"schema": "dr100-independent-private-scores-v1", "score_plan_sha256": expected, "rows": rows})
    result = {"schema": "dr100-independent-validation-result-v1", "completed": True, "score_plan_sha256": expected,
              "local_score_details_sha256": S.sha(DETAILS), "protected_scope_version": plan["scope_version"],
              "coverage": {"source_scenes": 20, "routed_seed_cases": 60, "incumbent_cases": 20, "source_policy_counts": {"G": 20}},
              "results": summarize(rows, plan), "runtime_parity": "pending separate requirement if numeric gate passes",
              "final_heldout_availability": plan["final_heldout_availability"], "scope_limits": plan["scope_limits"]}
    S.write_once(REPORT, result)
    print("INDEPENDENT_DR100_RESULT", S.sha(REPORT), "numeric_pass", result["results"]["all_three_seeds_numeric_passed"], flush=True)


def verify_scores(plan, spec, qualified, expected):
    report, digest = S.read_json(REPORT)
    details = S.read_json(DETAILS, report["local_score_details_sha256"])[0]
    S.need(report["completed"] and report["score_plan_sha256"] == details["score_plan_sha256"] == expected
           and report["results"] == summarize(details["rows"], plan), "Independent aggregate report differs")
    rows = details["rows"]
    rules = plan["numeric_screen"]
    old_l1 = math.fsum(row["incumbent"]["linear_l1_unclamped"] for row in rows) / len(rows)
    old_color = math.fsum(row["incumbent"]["mean_dE00"] for row in rows) / len(rows)
    for seed in S.SEEDS:
        values = [row["routed"][str(seed)] for row in rows]
        mids = [v["mid_signed"] for v in values if v["mid_signed"] is not None]
        low = [row["routed"][str(seed)]["mid_signed"] for row in rows if row["iso"] <= rules["low_iso_max"] and row["routed"][str(seed)]["mid_signed"] is not None]
        high = [row["routed"][str(seed)]["mid_signed"] for row in rows if row["iso"] >= rules["high_iso_min"] and row["routed"][str(seed)]["mid_signed"] is not None]
        coverage = len(mids) >= rules["min_measurable_all"] and min(len(low), len(high)) >= rules["min_measurable_per_iso"]
        good_mid = lambda group: bool(group) and abs(math.fsum(group) / len(group)) <= rules["mid_signed_abs"] and math.fsum(map(abs, group)) / len(group) <= rules["mid_mean_abs"]
        independent = {"midtone_coverage": coverage, "overall_mid_signed_and_absolute": coverage and good_mid(mids),
                       "zero_regression_vs_true_linear_as_shot_identity": all(row["routed"][str(seed)]["linear_l1_unclamped"] <= row["as_shot_identity"]["linear_l1_unclamped"] for row in rows),
                       "mean_linear_l1_below_incumbent": math.fsum(v["linear_l1_unclamped"] for v in values) / len(values) < old_l1,
                       "mean_color_error_below_incumbent": math.fsum(v["mean_dE00"] for v in values) / len(values) < old_color,
                       "high_iso_midtone_and_all_scene_frame_error": coverage and good_mid(high) and max(abs(v["frame_signed"]) for v in values) <= rules["frame_signed"]}
        S.need(report["results"]["per_seed"][str(seed)]["checks"] == independent, "Independent numerical gate arithmetic differs")
    proof = {r["case_id"]: r for r in P.read(PRIVATE_INPUT_PROOF)["rows"]}
    archived = S.read_committed(P.INCUMBENT)["per_scene"]
    models = load_models(spec)
    recorded = {row["case_id"]: row for row in details["rows"]}
    source = {row["case_id"]: row for row in qualified["rows"]}
    max_gaps = {key: 0.0 for key in METRICS}
    count = 0
    for name in spec["canary_case_ids"]:
        actual = score_case(source[name], qualified, proof, models, archived, spec)
        expected_row = recorded[name]
        a = [actual["incumbent"], *actual["routed"].values()]
        b = [expected_row["incumbent"], *expected_row["routed"].values()]
        for observed, original in zip(a, b, strict=True):
            for metric in METRICS:
                gap = abs(observed[metric] - original[metric])
                S.need(gap <= spec["canary_tolerances"][metric], "Independent numerical canary differs")
                max_gaps[metric] = max(max_gaps[metric], gap)
            count += 1
    S.need(S.sha(REPORT) == digest, "Report changed during independent verification")
    S.write_once(VERIFY, {"schema": "dr100-independent-validation-verification-v1", "verified": True, "score_plan_sha256": expected,
                         "report_sha256": digest, "local_score_details_sha256": report["local_score_details_sha256"],
                         "independently_reproduced_endpoint_cases": count, "max_metric_abs_gaps": max_gaps,
                         "numeric_passed": report["results"]["all_three_seeds_numeric_passed"], "scope": "Verified complete bounded DR100 benchmark, aggregate arithmetic and independently repeated CPU canaries. Broader routing acceptance remains separate."})
    print("INDEPENDENT_DR100_VERIFIED", S.sha(VERIFY), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-inputs", "prepare-score", "score", "verify-score"))
    parser.add_argument("--score-plan-sha")
    args = parser.parse_args()
    if args.command == "verify-inputs":
        verify_inputs()
    else:
        validation, _, qualified = metadata()
        if args.command == "prepare-score":
            S.write_once(SCORE_PLAN, score_spec(qualified))
            print("INDEPENDENT_SCORE_PLAN", S.sha(SCORE_PLAN), flush=True)
        else:
            S.need(bool(args.score_plan_sha), "Expected score-plan SHA required")
            spec = load_score_plan(args.score_plan_sha, qualified)
            score(validation, spec, qualified, args.score_plan_sha) if args.command == "score" else verify_scores(validation, spec, qualified, args.score_plan_sha)
