"""Resume the interrupted held-out score under a separately bound geometry amendment."""

import argparse
import ast
from collections import Counter
import inspect
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import tifffile

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_geometry_completion as Q
import run_finalheldout_routing_validation as E
import geometry_registration_metrics as G
from target_tiff import load_xraw_target_linear, resize_linear_rgb_to


CODE = Path(__file__).resolve()
PLAN = P.DIAG / "final-heldout-routing-completion-plan.json"
PREFLIGHT = P.DIAG / "final-heldout-routing-completion-preflight.json"
REPORT = P.DIAG / "final-heldout-routing-completion-result.json"
VERIFY = P.DIAG / "final-heldout-routing-completion-verification.json"
DETAILS = P.OUTPUT / "final-heldout-routing-completion-private-scores.json"
CASES = P.OUTPUT / "final-heldout-completion-score-cases"
PARITY = P.DIAG / "final-heldout-runtime-parity-verification.json"
KEYS = E.KEYS


def context():
    original = S.read_committed(E.PLAN)
    geometry_proof = S.read_committed(Q.REPORT)
    geometry_plan = S.read_committed(Q.PLAN)
    parity = S.read_committed(PARITY)
    S.need(geometry_proof["verified"] and geometry_proof["plan_sha256"] == S.sha(Q.PLAN) and geometry_proof["source_count"] == 94 and geometry_plan["original_score_plan_sha256"] == S.sha(E.PLAN), "Geometry amendment evidence differs")
    S.need(parity["verified"] and parity["real_cases_per_seed"] == 94 and parity["input_proof_sha256"] == S.sha(E.INPUT_PROOF), "Complete treated runtime parity differs")
    geometry = S.read_json(Q.PRIVATE, expected_sha=geometry_proof["local_geometry_sha256"])[0]
    old = S.read_json(Q.PRIVATE_CHECKPOINTS, expected_sha=geometry_proof["local_prior_score_checkpoint_manifest_sha256"])[0]
    _, _, manifest, inputs, refs = E.context()
    rows = {r["case_id"]: r for r in geometry["rows"]}
    previous = {r["case_id"]: r["sha256"] for r in old["rows"]}
    S.need(old["original_score_plan_sha256"] == S.sha(E.PLAN) and len(previous) == 50 and len(rows) == 94 and list(previous) == [r["case_id"] for r in manifest["rows"][:50]], "Interrupted checkpoint identity differs")
    S.need(all(rows[k]["group"] == "5178x7752" and S.sha(E.CASES / (k + ".json")) == digest for k, digest in previous.items()), "Original saved score bytes changed")
    S.need(not E.REPORT.exists() and not E.PRIVATE.exists(), "Original interrupted run unexpectedly finalized")
    for row in manifest["rows"]:
        case = row["case_id"]
        S.need(rows[case]["source_sha256"] == row["raf_sha256"] == refs[case]["source_sha256"] and rows[case]["input_seal_sha256"] == inputs[case]["seal_sha256"], "Geometry source binding differs")
    return original, manifest, inputs, refs, geometry, rows, previous


def alternate_score_case(row, manifest, proof, reference, models, support, spec, group):
    source, native = E.frame(row, manifest, proof, "G")
    neutral, n_native = E.frame(row, manifest, proof, "N")
    S.need(native == n_native == group["native_wh"] and source.shape == neutral.shape and row["capture_dynamic_range"] == 400 and row["kind"] == reference["kind"], "Alternate input geometry differs")
    path = Path(reference["file"])
    S.need(E.T.digest_file(path) == reference["sha256"] and row["raf_sha256"] == reference["source_sha256"], "Frozen target or source identity changed")
    height, width = source.shape[:2]
    full_target, target_width, target_height = load_xraw_target_linear(path)
    S.need(reference["orientation"] == reference["source_orientation"] == group["orientation"] == 8 and (target_width, target_height) == (5152, 7728) and [width, height] == group["working_wh"], "Alternate native reference geometry differs")
    target_rgb = resize_linear_rgb_to(full_target, width, height)
    del full_target
    S.need(source.shape == target_rgb.shape and np.isfinite(target_rgb).all(), "Target working geometry differs")
    S.need(E.T.digest_file(path) == reference["sha256"], "Target changed during score")
    target, g, n = E.tensor(target_rgb), E.tensor(source), E.tensor(neutral)
    result = {"case_id": row["case_id"], "kind": row["kind"], "capture_dr": 400, "as_shot_identity": E.metrics(g, target), "G": {}, "routed": {}, "fixed_geometry_matches": True, "alignment": None, "aligned_sensitivity": None}
    # The historical alternate geometry requires a tiny crop on the target.
    # Both primary arrays and all model inputs retain their original grid.
    target_before = target_rgb.copy()
    aligned_source = G.zoom_resample(source, group["source_window"])
    aligned_target = G.zoom_resample(target_rgb, group["target_window"])
    S.need(np.array_equal(target_before, target_rgb), "Primary target altered by sensitivity diagnostic")
    aligned_tensor = E.tensor(aligned_target)
    thresholds = spec["geometry"]["diagnostic_thresholds"]
    result["alignment"] = {"original": E.registration(target_rgb, source, thresholds), "fixed": E.registration(aligned_target, aligned_source, thresholds)}
    result["aligned_sensitivity"] = {"as_shot_identity": E.metrics(E.tensor(aligned_source), aligned_tensor), "G": {}, "routed": {}}
    condition = torch.ones(1, dtype=torch.float32)
    with torch.inference_mode():
        for seed in map(str, S.SEEDS):
            for model_arm, input_tensor, result_arm in (("G", g, "G"), ("neutral", n, "routed")):
                prediction = E.D.forward(models[seed, model_arm], support, input_tensor, condition, E.DEVICE)
                result[result_arm][seed] = E.metrics(prediction, target)
                rgb = prediction.squeeze(0).permute(1, 2, 0).cpu().numpy()
                result["aligned_sensitivity"][result_arm][seed] = E.metrics(E.tensor(G.zoom_resample(rgb, group["source_window"])), aligned_tensor)
    return result


def primary_equivalence():
    """Compare the actual primary statements with the immutable scorer."""
    def contract(function):
        tree = ast.parse(inspect.getsource(function))
        selected = {}
        targets = {"(source, native)", "(neutral, n_native)", "path", "(height, width)", "(full_target, target_width, target_height)", "target_rgb", "(target, g, n)", "condition", "prediction", "result[result_arm][seed]"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                key = ast.unparse(node.targets[0])
                if key in targets:
                    selected[key] = ast.unparse(node.value).replace("E.", "")
                if key == "result" and isinstance(node.value, ast.Dict):
                    for k, v in zip(node.value.keys, node.value.values):
                        if isinstance(k, ast.Constant) and k.value == "as_shot_identity":
                            selected["as_shot_identity"] = ast.unparse(v).replace("E.", "")
            elif isinstance(node, ast.For) and ast.unparse(node.target) == "(model_arm, input_tensor, result_arm)":
                selected["arms"] = ast.unparse(node.iter)
        S.need(len(selected) == len(targets) + 2, "Primary source equivalence coverage differs")
        return selected
    S.need(contract(E.score_case) == contract(alternate_score_case), "Alternate primary metric statements differ from original")


def synthetic_geometry_checks():
    rng = np.random.default_rng(1729)
    source = rng.random((1536, 1023, 3), dtype=np.float32)
    flat = np.full((1536, 1023, 3), 0.25, dtype=np.float32)
    thresholds = S.read_committed(E.PLAN)["geometry"]["diagnostic_thresholds"]
    for a in (source, flat):
        result = E.registration(a, a, thresholds)
        S.need(json.loads(json.dumps(result, allow_nan=False)) == result, "Registration result is not JSON stable")
    S.need(E.registration(source, source, thresholds)["passed"] and not E.registration(flat, flat, thresholds)["passed"], "Synthetic registration controls differ")
    strip = np.broadcast_to(np.linspace(0, 1, 1023, dtype=np.float32)[None, :, None], (1536, 1023, 3)).copy()
    before = strip.copy()
    corrected = G.zoom_resample(strip, [0.0005822981366459627, 0, 1, 1])
    S.need(np.array_equal(strip, before) and corrected[768, 0, 0] > strip[768, 0, 0] and abs(float(corrected[768, -1, 0] - strip[768, -1, 0])) < 1e-5, "Target sensitivity window edge or direction differs")
    asymmetric = np.arange(2 * 3 * 3, dtype=np.uint16).reshape(2, 3, 3) * 3000
    with tempfile.TemporaryDirectory() as tmp:
        for orientation, rotations in ((1, 0), (3, 2), (6, -1), (8, 1)):
            path = Path(tmp) / f"orientation-{orientation}.tif"
            tifffile.imwrite(path, asymmetric, photometric="rgb", extratags=[(274, "H", 1, orientation, False)])
            found, _, _ = load_xraw_target_linear(path)
            from target_tiff import _srgb_gamma_to_linear
            expected = np.rot90(_srgb_gamma_to_linear(asymmetric.astype(np.float32) / 65535.0), rotations)
            S.need(np.array_equal(found, expected), "Asymmetric synthetic TIFF rotation differs")


def design():
    original, manifest, _, _, geometry, rows, previous = context()
    primary_equivalence()
    synthetic_geometry_checks()
    proof = S.read_committed(Q.REPORT)
    remaining = [r for r in manifest["rows"] if r["case_id"] not in previous]
    S.need(Counter(rows[r["case_id"]]["group"] for r in remaining) == {"5178x7752": 19, "5149x7728": 25}, "Remaining score coverage differs")
    paths = [CODE, E.PLAN, P.ROOT / "training/run_finalheldout_routing_validation.py", Q.PLAN, Q.REPORT, PARITY, E.INPUT_PROOF, E.T.PUBLIC, E.I.VERIFY, E.I.REPORT]
    return {"schema": "final-heldout-routing-completion-plan-v1", "bindings": {S.relative(path): S.sha(path) for path in paths}, "original_score_plan_sha256": S.sha(E.PLAN), "local_prior_score_checkpoint_manifest_sha256": proof["local_prior_score_checkpoint_manifest_sha256"], "local_geometry_manifest_sha256": proof["local_geometry_sha256"], "original_case_count": 50, "remaining_case_count": 44, "geometry_groups": geometry["groups"], "numeric_screen": original["numeric_screen"], "endpoint_fingerprints": original["endpoint_fingerprints"], "coverage": original["coverage"], "scope_limits": original["scope_limits"], "primary_equivalence_tested": True, "synthetic_geometry_checks_passed": True, "original_canary_case_ids": original["canary_case_ids"], "alternate_geometry_canary_case_id": proof["alternate_geometry_canary_case_id"], "metric_tolerances": original["metric_tolerances"], "scope": "Metadata-only amendment after 50 completed case receipts and a native-dimension guard failure. Preserve all original score bytes; 19 remaining original-geometry and 25 alternate-geometry cases use the same frozen runtime-grid primary comparison and all endpoints/criteria. Geometry-specific source and target windows are a non-gating supplementary diagnostic. No interim saved score values were consulted when defining the amendment."}


def score_case(row, manifest, inputs, refs, models, support, original, geometry, row_geometry):
    case = row["case_id"]
    group = row_geometry[case]["group"]
    if group == "5178x7752":
        return E.score_case(row, manifest, inputs[case], refs[case], models, support, original)
    S.need(group == "5149x7728", "Unexpected source geometry")
    return alternate_score_case(row, manifest, inputs[case], refs[case], models, support, original, geometry["groups"][group])


def compare(actual, previous, tolerances):
    S.need(actual["case_id"] == previous["case_id"] and actual["kind"] == previous["kind"] and actual["alignment"] == previous["alignment"] and actual["fixed_geometry_matches"] == previous["fixed_geometry_matches"], "Canary identity or alignment differs")
    a = [actual["as_shot_identity"]]
    b = [previous["as_shot_identity"]]
    for arm in ("G", "routed"):
        for seed in map(str, S.SEEDS):
            a.append(actual[arm][seed]); b.append(previous[arm][seed])
    x, y = actual["aligned_sensitivity"], previous["aligned_sensitivity"]
    a.append(x["as_shot_identity"]); b.append(y["as_shot_identity"])
    for arm in ("G", "routed"):
        for seed in map(str, S.SEEDS):
            a.append(x[arm][seed]); b.append(y[arm][seed])
    gaps = {key: max(abs(u[key]-v[key]) for u, v in zip(a, b, strict=True)) for key in KEYS}
    S.need(all(gaps[key] <= tolerances[key] for key in KEYS), "Canary score reproduction differs")
    return gaps


def old_case(case, previous, original_sha):
    path = E.CASES / (case + ".json")
    saved = S.read_json(path, expected_sha=previous[case])[0]
    S.need(saved["score_plan_sha256"] == original_sha and saved["row"]["case_id"] == case, "Original score receipt changed")
    return saved["row"]


def preflight(plan):
    original, manifest, inputs, refs, geometry, row_geometry, previous = context()
    models, support = E.load_models(original)
    gaps = {key: 0.0 for key in KEYS}
    checked = 0
    for row in manifest["rows"]:
        case = row["case_id"]
        if case in plan["original_canary_case_ids"]:
            S.need(case in previous, "Frozen original canary was not scored before interruption")
            actual = score_case(row, manifest, inputs, refs, models, support, original, geometry, row_geometry)
            values = compare(actual, old_case(case, previous, plan["original_score_plan_sha256"]), plan["metric_tolerances"])
            gaps = {key: max(gaps[key], values[key]) for key in KEYS}
            checked += 1
    S.need(checked == 2, "Original pre-resume canary coverage differs")
    E.write_atomic(PREFLIGHT, {"schema": "final-heldout-routing-completion-preflight-v1", "verified": True, "plan_sha256": S.sha(PLAN), "original_case_receipts_preserved": 50, "original_canaries_reproduced": checked, "endpoint_cases_reproduced": 12, "max_metric_abs_gaps": gaps})
    print("FINAL_COMPLETION_PREFLIGHT", S.sha(PREFLIGHT), flush=True)


def group_summary(rows, geometry_by_case):
    answer = {}
    for key in ("5178x7752", "5149x7728"):
        group = [r for r in rows if geometry_by_case[r["case_id"]]["group"] == key]
        def descriptive(items):
            pairs = [(row["G"][str(seed)], row["routed"][str(seed)], row["as_shot_identity"]) for row in items for seed in S.SEEDS]
            return {"scene_seed_count": len(pairs), "mean_dE00_delta": E.I.mean(b["mean_dE00"]-a["mean_dE00"] for a,b,_ in pairs), "mean_scene_p95_delta": E.I.mean(b["p95_dE00"]-a["p95_dE00"] for a,b,_ in pairs), "L1_regressions_vs_identity": sum(b["linear_l1_unclamped"]>c["linear_l1_unclamped"] for _,b,c in pairs)}
        answer[key] = {"scene_count": len(group), "primary_descriptive": descriptive(group), "sensitivity_descriptive": descriptive([r["aligned_sensitivity"] for r in group]), "registration_measured": len(group), "original_registration_passed": sum(r["alignment"]["original"]["passed"] for r in group), "fixed_registration_passed": sum(r["alignment"]["fixed"]["passed"] for r in group)}
    return answer


def run(plan):
    ready = S.read_committed(PREFLIGHT)
    S.need(ready["verified"] and ready["plan_sha256"] == S.sha(PLAN), "Original canaries must reproduce before resumption")
    original, manifest, inputs, refs, geometry, row_geometry, previous = context()
    models, support = E.load_models(original)
    CASES.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in manifest["rows"]:
        case = row["case_id"]
        if case in previous:
            result = old_case(case, previous, plan["original_score_plan_sha256"])
        else:
            path = CASES / (case + ".json")
            if path.exists():
                saved = P.read(path)
                S.need(saved["completion_plan_sha256"] == S.sha(PLAN) and saved["row"]["case_id"] == case, "Completion case provenance differs")
                result = saved["row"]
            else:
                result = score_case(row, manifest, inputs, refs, models, support, original, geometry, row_geometry)
                E.write_atomic(path, {"completion_plan_sha256": S.sha(PLAN), "row": result})
        rows.append(result)
        print("FINAL_COMPLETION_CASE", len(rows), 94, flush=True)
    S.need(len(list(CASES.glob("final-*.json"))) == 44 and len({r["case_id"] for r in rows}) == 94, "Original and continuation cases do not form complete disjoint coverage")
    results = E.aggregate(rows, original)
    groups = group_summary(rows, row_geometry)
    details = {"schema": "final-heldout-routing-completion-private-scores-v1", "completion_plan_sha256": S.sha(PLAN), "rows": rows}
    if DETAILS.exists():
        S.need(P.read(DETAILS) == details, "Private completion aggregate differs")
    else:
        E.write_atomic(DETAILS, details)
    report = {"schema": "final-heldout-routing-completion-result-v1", "completed": True, "completion_plan_sha256": S.sha(PLAN), "original_score_plan_sha256": plan["original_score_plan_sha256"], "original_run_interrupted_after_cases": 50, "original_case_receipts_reused": 50, "completion_case_receipts": 44, "local_score_details_sha256": S.sha(DETAILS), "coverage": original["coverage"], "results": results, "geometry_descriptive": groups, "scope_limits": original["scope_limits"], "sensitivity_interpretation": "Non-gating paired differences under prior group-specific windows. DR100's already evaluated identity cohort contributes exactly zero route difference. Alignment and absolute metrics are geometry-dependent. Primary screen remains the frozen decision."}
    E.write_atomic(REPORT, report)
    print("FINAL_COMPLETION_REPORT", S.sha(REPORT), results["primary"]["numeric_passed"], flush=True)


def verify(plan):
    report = S.read_committed(REPORT)
    pre = S.read_committed(PREFLIGHT)
    saved = S.read_json(DETAILS, expected_sha=report["local_score_details_sha256"])[0]
    original, manifest, inputs, refs, geometry, row_geometry, previous = context()
    rows = saved["rows"]
    S.need(report["completion_plan_sha256"] == saved["completion_plan_sha256"] == pre["plan_sha256"] == S.sha(PLAN) and report["results"] == E.aggregate(rows, original) and report["geometry_descriptive"] == group_summary(rows, row_geometry), "Completion aggregate arithmetic differs")
    for row in rows:
        case = row["case_id"]
        if case in previous:
            S.need(row == old_case(case, previous, plan["original_score_plan_sha256"]), "Original aggregate row differs")
        else:
            S.need(P.read(CASES / (case + ".json")) == {"completion_plan_sha256": S.sha(PLAN), "row": row}, "Continuation aggregate row differs")
    combined = E.dr100_rows() + rows
    delta = np.asarray([[r["routed"][str(s)]["mean_dE00"] - r["G"][str(s)]["mean_dE00"] for s in S.SEEDS] for r in combined])
    p95 = np.asarray([[r["routed"][str(s)]["p95_dE00"] - r["G"][str(s)]["p95_dE00"] for s in S.SEEDS] for r in combined])
    l1 = np.asarray([[r["routed"][str(s)]["linear_l1_unclamped"] - r["as_shot_identity"]["linear_l1_unclamped"] for s in S.SEEDS] for r in combined])
    c = plan["numeric_screen"]
    S.need(delta.shape == p95.shape == l1.shape == (114,3) and np.isfinite(delta).all() and np.isfinite(p95).all() and np.isfinite(l1).all(), "Independent arithmetic coverage differs")
    checks = {"pooled_mean_dE00_delta": delta.mean() <= c["pooled_mean_dE00_delta_max"], "each_seed_mean_dE00_delta": bool((delta.mean(axis=0) < c["each_seed_mean_dE00_delta_strict_max"]).all()), "pooled_mean_scene_p95_delta": p95.mean() <= c["pooled_mean_scene_p95_delta_max"], "treated_mean_dE00_delta": delta[20:].mean() < c["treated_pooled_mean_dE00_delta_strict_max"], "identity_each_seed_mean_delta": bool((delta[:20].mean(axis=0) <= c["identity_each_seed_mean_dE00_delta_max"]).all()), "zero_L1_regressions_vs_identity": bool((l1 <= 0).all())}
    S.need(checks == report["results"]["primary"]["checks"] and int((l1 > 0).sum()) == report["results"]["primary"]["pooled"]["routed_L1_regressions_vs_as_shot_identity"], "Independent numeric gates differ")
    models, support = E.load_models(original)
    case = plan["alternate_geometry_canary_case_id"]
    row = next(r for r in manifest["rows"] if r["case_id"] == case)
    actual = score_case(row, manifest, inputs, refs, models, support, original, geometry, row_geometry)
    previous_row = next(r for r in rows if r["case_id"] == case)
    gaps = compare(actual, previous_row, plan["metric_tolerances"])
    gaps = {key: max(gaps[key], pre["max_metric_abs_gaps"][key]) for key in KEYS}
    E.write_atomic(VERIFY, {"schema": "final-heldout-routing-completion-verification-v1", "verified": True, "report_sha256": S.sha(REPORT), "completion_plan_sha256": S.sha(PLAN), "local_details_sha256": S.sha(DETAILS), "original_canaries_reproduced_before_resume": 2, "alternate_geometry_canaries_reproduced": 1, "independently_reproduced_endpoint_cases": 18, "max_metric_abs_gaps": gaps, "numeric_passed": report["results"]["primary"]["numeric_passed"], "scope": "Independent direct aggregate arithmetic; selected original and alternate-geometry CPU repeatability checks with identity and sensitivity metrics, same verified scorer helpers. No model selection."})
    print("FINAL_COMPLETION_VERIFIED", S.sha(VERIFY), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "preflight", "run", "verify", "synthetic"))
    args = parser.parse_args()
    if args.command == "synthetic":
        primary_equivalence()
        synthetic_geometry_checks()
        print("SYNTHETIC_COMPLETION_CHECKS_PASSED", flush=True)
    elif args.command == "design":
        S.write_once(PLAN, design())
        print("FINAL_COMPLETION_PLAN", S.sha(PLAN), flush=True)
    else:
        plan = S.read_committed(PLAN)
        S.need(plan == design(), "Completion plan bindings differ")
        {"preflight": preflight, "run": run, "verify": verify}[args.command](plan)
