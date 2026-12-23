"""Score the complete frozen finalHeldOut routing comparison once, locally."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_routing_inputs as A
import verify_finalheldout_references as T
import run_dr100_independent_validation as I
import run_dr100_support_study as R
import neutral_wb_study_data as D
import fjlrg_v2 as V
import fjnrgb_profile as F
from target_tiff import load_xraw_target_linear, resize_linear_rgb_to
from provia_color_pilot import dev_metrics
import geometry_registration_metrics as G
from diagnose_common_geometry import measure


PLAN = P.DIAG / "final-heldout-routing-score-plan.json"
REPORT = P.DIAG / "final-heldout-routing-result.json"
VERIFY = P.DIAG / "final-heldout-routing-verification.json"
PRIVATE = P.OUTPUT / "final-heldout-routing-score-details.json"
CASES = P.OUTPUT / "final-heldout-score-cases"
INPUT_PROOF = P.DIAG / "final-heldout-routing-input-verification.json"
INPUT_LOCAL = P.OUTPUT / "final-heldout-routing-input-verification.json"
ALIGN = P.DIAG / "dr100-candidate-reference-alignment-and-clearance.json"
DEVICE = torch.device("cpu")
KEYS = I.METRICS


def context():
    input_plan = S.read_committed(A.PLAN)
    inputs = S.read_committed(INPUT_PROOF)
    references = S.read_committed(T.PUBLIC)
    dr100 = S.read_committed(I.VERIFY)
    route = S.read_committed(P.ROUTE_PLAN)
    S.need(inputs["verified"] and inputs["source_count"] == inputs["exact_as_shot_controls"] == inputs["exact_treatment_repeats"] == 94 and inputs["plan_sha256"] == S.sha(A.PLAN), "Complete source input verification required")
    S.need(references["verified"] and references["reference_count"] == 94 and references["new_verified"] == 53 and references["existing_verified"] == 41, "Complete camera reference verification required")
    S.need(dr100["verified"] and dr100["numeric_passed"] and dr100["report_sha256"] == S.sha(I.REPORT), "DR100 independent validation differs")
    manifest = S.read_json(A.LOCAL, expected_sha=input_plan["local_manifest_sha256"])[0]
    proofs = S.read_json(INPUT_LOCAL, expected_sha=inputs["local_proof_sha256"])[0]["rows"]
    target_manifest = S.read_json(T.PRIVATE, expected_sha=references["local_manifest_sha256"])[0]
    S.need(target_manifest["readiness_sha256"] == references["readiness_sha256"] == S.sha(T.R.REPORT) and target_manifest["inventory_sha256"] == references["inventory_sha256"], "Qualified reference inventory binding differs")
    targets = target_manifest["rows"]
    S.need(len(manifest["rows"]) == len(proofs) == len(targets) == 94 and [r["case_id"] for r in manifest["rows"]] == [r["case_id"] for r in proofs] == [r["case_id"] for r in targets], "Complete score roster differs")
    S.need(all((r["raf_sha256"], r["kind"]) == (t["source_sha256"], t["kind"]) and t["source_orientation"] == t["orientation"] for r, t in zip(manifest["rows"], targets, strict=True)), "Reference source identity or orientation differs")
    return input_plan, route, manifest, {r["case_id"]: r for r in proofs}, {r["case_id"]: r for r in targets}


def design():
    input_plan, route, manifest, _, _ = context()
    geometry = S.read_committed(ALIGN)["geometry"]
    S.need(geometry["working_wh"] == [1026, 1536] and geometry["historical_geometry"]["tiff_window_xy"] == [0, 0, 1, 1], "Historical geometry differs")
    paths = [Path(__file__).resolve(), A.CODE, A.PLAN, INPUT_PROOF, T.PUBLIC, P.ROUTE_PLAN, P.ROUTE_VERIFY, R.EXECUTION, S.PLAN, I.REPORT, I.VERIFY, ALIGN]
    paths.extend(P.ROOT / "training" / name for name in ("verify_finalheldout_references.py", "run_dr100_independent_validation.py", "geometry_registration_metrics.py", "diagnose_common_geometry.py", "target_tiff.py", "provia_color_pilot.py", "color_metrics.py", "neutral_wb_study_data.py", "matched_gamma_data.py", "run_dr100_support_study.py", "model.py", "fjlrg_v2.py", "fjnrgb_profile.py"))
    return {"schema": "final-heldout-routing-score-plan-v1", "bindings": {S.relative(path): S.sha(path) for path in paths}, "input_plan_sha256": S.sha(A.PLAN), "local_input_proof_sha256": S.sha(INPUT_LOCAL), "local_reference_manifest_sha256": S.sha(T.PRIVATE), "endpoint_fingerprints": input_plan["evaluation_design"]["endpoint_fingerprints"], "cpu_threads": route["cpu_threads"], "numeric_screen": input_plan["evaluation_design"]["numeric_screen"], "canary_case_ids": input_plan["canary_case_ids"], "metric_tolerances": route["metric_tolerances"],
            "geometry": {"primary": "Existing oriented linear area resize to the full historical working grid. Source and both model predictions retain the runtime grid; no per-scene warp.", "sensitivity": "For matching portrait geometry only, apply the already documented fixed historical source window to both predictions and raw identity after inference, then compare to the same target. This is a paired spatial sensitivity measurement; no fitted alignment or model input change.", "expected_native_wh": [5178, 7752], "working_wh": geometry["working_wh"], "tiff_orientation": 8, "fixed_source_window": geometry["historical_geometry"]["source_window_xy"], "diagnostic_thresholds": geometry["thresholds"]},
            "coverage": input_plan["evaluation_design"]["combined_counts"], "scope_limits": input_plan["evaluation_design"]["limits"], "verification": "Independent stored score arithmetic and one metadata-selected case of each treated branch per paired seed."}


def load_models(plan):
    execution = S.read_committed(R.EXECUTION)
    support = S.read_committed(S.PLAN, execution["design_sha256"])
    scope = SimpleNamespace(plan=support, design_sha=execution["design_sha256"], readiness_sha=execution["pair_readiness_sha256"])
    models = {}
    torch.set_num_threads(plan["cpu_threads"])
    for seed in S.SEEDS:
        for arm in S.ARMS:
            checkpoint, digest = R.endpoint(scope, S.sha(R.EXECUTION), seed, arm)
            S.need(digest == plan["endpoint_fingerprints"][f"{seed}/{arm}"], "Frozen endpoint differs")
            model = D.initialise(support, seed, DEVICE)
            model.load_state_dict(checkpoint["model"], strict=True)
            models[str(seed), arm] = model.eval()
    return models, support


def tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(0)


def frame(row, manifest, proof, arm):
    folder = A.FOLDERS / row["case_id"]
    S.need(S.sha(folder / "seal.json") == proof["seal_sha256"], "Verified source seal changed")
    info = P.read(folder / "seal.json")["arms"][arm]
    path = folder / (arm + info["extension"])
    S.need(S.sha(path) == info["sha256"] and S.sha(path.with_name(path.name + ".json")) == info["sidecar_sha256"], "Verified input bytes changed")
    kwargs = {"expected_source_sha256": row["raf_sha256"], "expected_wasm_sha256": manifest["wasm_sha256"]}
    decoded = F.load(path, **kwargs) if arm == "N" and row["kind"] == "P" else V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT if arm == "G" else V.CONTRACT_AUTOWB, **kwargs)
    return decoded.to_unit_float32(), info["native_size"]


def metrics(prediction, target):
    S.need(torch.isfinite(prediction).all().item(), "Nonfinite model output")
    values = dev_metrics(prediction, target)
    return {key: values[key] for key in KEYS}


def registration(target, source, thresholds):
    value = measure(target, source)["summary"]
    good = value["usable_tiles"] >= thresholds["minimum_usable_tiles"] and value["median_abs_dx"] <= thresholds["maximum_median_abs_dx"] and value["median_abs_dy"] <= thresholds["maximum_median_abs_dy"] and value["p95_shift_norm"] <= thresholds["maximum_p95_shift_norm"]
    return {**value, "passed": good}


def score_case(row, manifest, proof, reference, models, support, spec):
    source, native = frame(row, manifest, proof, "G")
    neutral, n_native = frame(row, manifest, proof, "N")
    S.need(native == n_native and source.shape == neutral.shape and row["capture_dynamic_range"] == 400 and row["kind"] == reference["kind"], "Input geometry/reference role differs")
    path = Path(reference["file"])
    S.need(T.digest_file(path) == reference["sha256"] and row["raf_sha256"] == reference["source_sha256"], "Frozen target or source identity changed")
    height, width = source.shape[:2]
    full_target, target_width, target_height = load_xraw_target_linear(path)
    orientation = reference["source_orientation"]
    S.need(reference["orientation"] == orientation and orientation in (1, 3, 6, 8), "Source and reference orientation differ")
    portrait = orientation in (6, 8)
    S.need(native == ([5178, 7752] if portrait else [7752, 5178]) and (target_width, target_height) == ((5152, 7728) if portrait else (7728, 5152)), "Source/reference native geometry requires separate qualification")
    target_rgb = resize_linear_rgb_to(full_target, width, height)
    del full_target
    S.need(source.shape == target_rgb.shape and np.isfinite(target_rgb).all(), "Target working geometry differs")
    S.need(T.digest_file(path) == reference["sha256"], "Target changed during score")
    target, g, n = tensor(target_rgb), tensor(source), tensor(neutral)
    geom = spec["geometry"]
    matching = native == geom["expected_native_wh"] and [width, height] == geom["working_wh"] and reference["orientation"] == geom["tiff_orientation"]
    fixed = geom["fixed_source_window"]
    result = {"case_id": row["case_id"], "kind": row["kind"], "capture_dr": 400, "as_shot_identity": metrics(g, target), "G": {}, "routed": {}, "fixed_geometry_matches": matching, "alignment": None, "aligned_sensitivity": None}
    if matching:
        aligned_source = G.zoom_resample(source, fixed)
        result["alignment"] = {"original": registration(target_rgb, source, geom["diagnostic_thresholds"]), "fixed": registration(target_rgb, aligned_source, geom["diagnostic_thresholds"])}
        result["aligned_sensitivity"] = {"as_shot_identity": metrics(tensor(aligned_source), target), "G": {}, "routed": {}}
    condition = torch.ones(1, dtype=torch.float32)
    with torch.inference_mode():
        for seed in map(str, S.SEEDS):
            for model_arm, input_tensor, result_arm in (("G", g, "G"), ("neutral", n, "routed")):
                prediction = D.forward(models[seed, model_arm], support, input_tensor, condition, DEVICE)
                result[result_arm][seed] = metrics(prediction, target)
                if matching:
                    rgb = prediction.squeeze(0).permute(1, 2, 0).cpu().numpy()
                    result["aligned_sensitivity"][result_arm][seed] = metrics(tensor(G.zoom_resample(rgb, fixed)), target)
    return result


def summary(rows, criteria):
    seeds = list(map(str, S.SEEDS))
    def comparisons(group, seed_list):
        pair = [(r["G"][s], r["routed"][s], r["as_shot_identity"]) for r in group for s in seed_list]
        return {"scene_seed_count": len(pair), "G_mean_dE00": I.mean(a["mean_dE00"] for a, _, _ in pair), "routed_mean_dE00": I.mean(b["mean_dE00"] for _, b, _ in pair), "mean_dE00_delta": I.mean(b["mean_dE00"] - a["mean_dE00"] for a, b, _ in pair), "mean_scene_p95_delta": I.mean(b["p95_dE00"] - a["p95_dE00"] for a, b, _ in pair), "G_mean_L1": I.mean(a["linear_l1_unclamped"] for a, _, _ in pair), "routed_mean_L1": I.mean(b["linear_l1_unclamped"] for _, b, _ in pair), "routed_L1_regressions_vs_as_shot_identity": sum(b["linear_l1_unclamped"] > c["linear_l1_unclamped"] for _, b, c in pair), "routed_color_regressions_vs_G": sum(b["mean_dE00"] > a["mean_dE00"] for a, b, _ in pair)}
    pooled = comparisons(rows, seeds)
    per_seed = {s: comparisons(rows, [s]) for s in seeds}
    groups = {kind: comparisons([r for r in rows if r["kind"] == kind], seeds) for kind in ("G", "P", "W")}
    treated = comparisons([r for r in rows if r["kind"] in ("P", "W")], seeds)
    identity = {s: comparisons([r for r in rows if r["kind"] == "G"], [s]) for s in seeds}
    checks = {"pooled_mean_dE00_delta": pooled["mean_dE00_delta"] <= criteria["pooled_mean_dE00_delta_max"], "each_seed_mean_dE00_delta": all(v["mean_dE00_delta"] < criteria["each_seed_mean_dE00_delta_strict_max"] for v in per_seed.values()), "pooled_mean_scene_p95_delta": pooled["mean_scene_p95_delta"] <= criteria["pooled_mean_scene_p95_delta_max"], "treated_mean_dE00_delta": treated["mean_dE00_delta"] < criteria["treated_pooled_mean_dE00_delta_strict_max"], "identity_each_seed_mean_delta": all(v["mean_dE00_delta"] <= criteria["identity_each_seed_mean_dE00_delta_max"] for v in identity.values()), "zero_L1_regressions_vs_identity": pooled["routed_L1_regressions_vs_as_shot_identity"] == 0}
    return {"pooled": pooled, "per_seed": per_seed, "per_policy": groups, "treated": treated, "identity_per_seed": identity, "checks": checks, "numeric_passed": all(checks.values())}


def dr100_rows():
    verification = S.read_committed(I.VERIFY)
    saved = S.read_json(I.DETAILS, expected_sha=verification["local_score_details_sha256"])[0]
    S.need(len(saved["rows"]) == 20 and all(r["kind"] == "G" for r in saved["rows"]), "DR100 identity coverage differs")
    return [{"case_id": r["case_id"], "kind": "G", "capture_dr": 100, "as_shot_identity": r["as_shot_identity"], "G": r["routed"], "routed": r["routed"]} for r in saved["rows"]]


def aggregate(rows, spec):
    S.need(len(rows) == 94 and Counter(r["kind"] for r in rows) == {"P": 92, "W": 2}, "Score coverage differs")
    g = dr100_rows()
    primary = summary(g + rows, spec["numeric_screen"])
    matching = [r for r in rows if r["fixed_geometry_matches"]]
    alignment = {"matching_historical_geometry": len(matching), "original_screen_passed": sum(r["alignment"]["original"]["passed"] for r in matching), "fixed_window_screen_passed": sum(r["alignment"]["fixed"]["passed"] for r in matching)}
    aligned = None
    if len(matching) == 94:
        aligned = summary(g + [{"kind": r["kind"], **r["aligned_sensitivity"]} for r in matching], spec["numeric_screen"])
    return {"primary": primary, "alignment_diagnostic": alignment, "fixed_window_sensitivity": aligned, "historical_geometry_qualified_for_all_treated_scenes": alignment["fixed_window_screen_passed"] == 94}


def actual_rows(spec, expected):
    _, _, manifest, proofs, references = context()
    models, support = load_models(spec)
    CASES.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in manifest["rows"]:
        case = row["case_id"]
        path = CASES / (case + ".json")
        if path.exists():
            saved = P.read(path)
            S.need(saved["score_plan_sha256"] == expected and saved["row"]["case_id"] == case and saved["row"]["kind"] == row["kind"], "Stored score case differs")
            result = saved["row"]
        else:
            result = score_case(row, manifest, proofs[case], references[case], models, support, spec)
            write_atomic(path, {"score_plan_sha256": expected, "row": result})
        rows.append(result)
        print("FINAL_HELDOUT_CASE_SCORED", len(rows), 94, flush=True)
    return rows


def write_atomic(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="score-stage-", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    S.need(not path.exists(), "Score artifact appeared concurrently")
    temporary.rename(path)


def run(spec, expected):
    S.need(not REPORT.exists(), "Independent final-held-out score already exists")
    if PRIVATE.exists():
        saved = P.read(PRIVATE)
        S.need(saved["score_plan_sha256"] == expected and len(saved["rows"]) == 94, "Incomplete aggregate recovery evidence differs")
        rows = saved["rows"]
        for row in rows:
            S.need(P.read(CASES / (row["case_id"] + ".json")) == {"score_plan_sha256": expected, "row": row}, "Stored case differs from aggregate recovery evidence")
    else:
        rows = actual_rows(spec, expected)
    results = aggregate(rows, spec)
    if not PRIVATE.exists():
        write_atomic(PRIVATE, {"schema": "final-heldout-routing-private-scores-v1", "score_plan_sha256": expected, "rows": rows})
    write_atomic(REPORT, {"schema": "final-heldout-routing-result-v1", "completed": True, "score_plan_sha256": expected, "local_score_details_sha256": S.sha(PRIVATE), "coverage": spec["coverage"], "results": results, "scope_limits": spec["scope_limits"]})
    print("FINAL_HELDOUT_RESULT", S.sha(REPORT), results["primary"]["numeric_passed"], flush=True)


def verify(spec, expected):
    report = S.read_committed(REPORT)
    saved = S.read_json(PRIVATE, expected_sha=report["local_score_details_sha256"])[0]
    S.need(saved["score_plan_sha256"] == report["score_plan_sha256"] == expected and aggregate(saved["rows"], spec) == report["results"], "Aggregate score differs")
    # Recompute the gate directly from the case/seed measurements as a second
    # calculation independent of the report's grouping helpers.
    combined = dr100_rows() + saved["rows"]
    mean_delta = np.asarray([[r["routed"][str(s)]["mean_dE00"] - r["G"][str(s)]["mean_dE00"] for s in S.SEEDS] for r in combined])
    p95_delta = np.asarray([[r["routed"][str(s)]["p95_dE00"] - r["G"][str(s)]["p95_dE00"] for s in S.SEEDS] for r in combined])
    l1_delta = np.asarray([[r["routed"][str(s)]["linear_l1_unclamped"] - r["as_shot_identity"]["linear_l1_unclamped"] for s in S.SEEDS] for r in combined])
    c = spec["numeric_screen"]
    primary = report["results"]["primary"]
    S.need(mean_delta.shape == p95_delta.shape == l1_delta.shape == (114, 3) and np.isfinite(mean_delta).all() and np.isfinite(p95_delta).all() and np.isfinite(l1_delta).all(), "Independent score arithmetic coverage differs")
    independent = {"pooled_mean_dE00_delta": mean_delta.mean() <= c["pooled_mean_dE00_delta_max"], "each_seed_mean_dE00_delta": bool((mean_delta.mean(axis=0) < c["each_seed_mean_dE00_delta_strict_max"]).all()), "pooled_mean_scene_p95_delta": p95_delta.mean() <= c["pooled_mean_scene_p95_delta_max"], "treated_mean_dE00_delta": mean_delta[20:].mean() < c["treated_pooled_mean_dE00_delta_strict_max"], "identity_each_seed_mean_delta": bool((mean_delta[:20].mean(axis=0) <= c["identity_each_seed_mean_dE00_delta_max"]).all()), "zero_L1_regressions_vs_identity": bool((l1_delta <= 0).all())}
    S.need(primary["checks"] == independent and primary["pooled"]["routed_L1_regressions_vs_as_shot_identity"] == int((l1_delta > 0).sum()), "Independent gate arithmetic differs")
    _, _, manifest, proofs, references = context()
    models, support = load_models(spec)
    recorded = {r["case_id"]: r for r in saved["rows"]}
    max_errors = {k: 0.0 for k in KEYS}
    count = 0
    for row in manifest["rows"]:
        case = row["case_id"]
        if case not in spec["canary_case_ids"]:
            continue
        actual = score_case(row, manifest, proofs[case], references[case], models, support, spec)
        previous = recorded[case]
        S.need(actual["fixed_geometry_matches"] == previous["fixed_geometry_matches"] and actual["alignment"] == previous["alignment"], "Canary registration differs")
        for key in KEYS:
            gap = abs(actual["as_shot_identity"][key] - previous["as_shot_identity"][key])
            S.need(gap <= spec["metric_tolerances"][key], "Identity baseline reproduction differs")
            max_errors[key] = max(max_errors[key], gap)
            if actual["fixed_geometry_matches"]:
                gap = abs(actual["aligned_sensitivity"]["as_shot_identity"][key] - previous["aligned_sensitivity"]["as_shot_identity"][key])
                S.need(gap <= spec["metric_tolerances"][key], "Aligned identity baseline reproduction differs")
                max_errors[key] = max(max_errors[key], gap)
        for arm in ("G", "routed"):
            for seed in map(str, S.SEEDS):
                for key in KEYS:
                    gap = abs(actual[arm][seed][key] - previous[arm][seed][key])
                    S.need(gap <= spec["metric_tolerances"][key], "Canary metric reproduction differs")
                    max_errors[key] = max(max_errors[key], gap)
                    if actual["fixed_geometry_matches"]:
                        aligned_gap = abs(actual["aligned_sensitivity"][arm][seed][key] - previous["aligned_sensitivity"][arm][seed][key])
                        S.need(aligned_gap <= spec["metric_tolerances"][key], "Aligned canary metric reproduction differs")
                        max_errors[key] = max(max_errors[key], aligned_gap)
                count += 1
    S.need(count == 12, "Treated canary endpoint coverage differs")
    S.write_once(VERIFY, {"schema": "final-heldout-routing-verification-v1", "verified": True, "report_sha256": S.sha(REPORT), "score_plan_sha256": expected, "local_details_sha256": S.sha(PRIVATE), "independently_reproduced_endpoint_cases": count, "max_metric_abs_gaps": max_errors, "numeric_passed": report["results"]["primary"]["numeric_passed"], "scope": "Saved aggregate reconstruction and independent CPU endpoint reproduction of two frozen source-metadata canaries. No model selection."})
    print("FINAL_HELDOUT_SCORE_VERIFIED", S.sha(VERIFY), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "run", "verify"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    if args.command == "design":
        S.write_once(PLAN, design())
        print("FINAL_HELDOUT_SCORE_PLAN", S.sha(PLAN), flush=True)
    else:
        S.need(bool(args.plan_sha), "Expected scoring plan fingerprint required")
        spec = S.read_committed(PLAN, args.plan_sha)
        S.need(spec == design(), "Scoring plan or bindings changed")
        (run if args.command == "run" else verify)(spec, args.plan_sha)
