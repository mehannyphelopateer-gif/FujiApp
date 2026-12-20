"""Fixed-output reference sensitivity on the nine candidate pairs, without training."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile

import fjlrg_v2 as V
import geometry_registration_metrics as R
from color_metrics import ciede2000, linear_srgb_to_lab, self_test
from target_tiff import load_xraw_target_linear_matching
from verify_dr100_candidate_repeats import DIAG, ROOT, NAMES, need, read_json, sha


PREFIX = "dr100-candidate-"
PLAN = DIAG / f"{PREFIX}reference-fixed-snapshot-plan.json"
RESULT = DIAG / f"{PREFIX}reference-fixed-snapshot-result.json"
EVIDENCE = (
    "input-manifest", "input-verification", "reference-manifest",
    "reference-verification", "reference-full-set-readiness",
    "reference-alignment-and-clearance", "reference-variation-screen-result",
    "reference-panel-result", "all-protected-scope-clearance",
)
CODE = (
    "diagnose_dr100_reference_sensitivity.py", "fjlrg_v2.py", "target_tiff.py",
    "geometry_registration_metrics.py", "color_metrics.py",
    "verify_dr100_candidate_repeats.py", "data/ciede2000-sharma-testdata.txt",
)
REFERENCES = Path("calibration-input/dr100-candidate-references")
INPUTS = Path("training/checkpoints/dr100-candidate-inputs")


def write_once(path, payload):
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def by_name(rows):
    need(tuple(row["name"] for row in rows) == NAMES, "Candidate roster changed")
    return {row["name"]: row for row in rows}


def prepare_plan():
    files = {key: DIAG / f"{PREFIX}{key}.json" for key in EVIDENCE}
    records = {key: read_json(path, committed=True)[0] for key, path in files.items()}
    manifest = records["input-manifest"]
    verification = records["input-verification"]
    reference_verification = records["reference-verification"]
    clearance = records["all-protected-scope-clearance"]
    alignment = records["reference-alignment-and-clearance"]["geometry"]
    variation = records["reference-variation-screen-result"]
    panel = records["reference-panel-result"]
    need(verification["verified"] and not verification["canary_only"], "Incomplete G verification")
    need(verification["manifest_sha256"] == sha(files["input-manifest"]), "G manifest differs")
    need(reference_verification["reference_manifest_sha256"] == sha(files["reference-manifest"]),
         "Reference manifest differs")
    need(clearance["data_boundary_status"] == "pass_for_exact_candidate_manifest_and_all_five_protected_scope_versions"
         and clearance["bindings"][str(files["input-manifest"].relative_to(ROOT))] == verification["manifest_sha256"],
         "Candidate data boundary differs")
    need(alignment["summary"]["historical_geometry_hypothesis"]["passes"] == len(NAMES),
         "Historical geometry did not pass")
    need(panel["combined_nine_scene_diagnostic"]["coarse_working_passes"] == 23,
         "Coarse repeat coverage differs")
    need(not any(record.get("training_admission") for record in records.values()), "Unexpected admission")

    inputs = by_name(verification["rows"])
    source = by_name(manifest["scenes"])
    acquired = by_name(reference_verification["rows"])
    ready = by_name(records["reference-full-set-readiness"]["rows"])
    registered = by_name(alignment["rows"])
    need(tuple(row["name"] for row in panel["rows"]) == NAMES[1:], "Repeat panel roster differs")
    repeats = {row["name"]: row for row in panel["rows"]}
    need(len(variation["six_saved_tiff_inputs"]) == 6 and len(variation["pairs"]) == 15,
         "First-scene repeat roster differs")
    geometry = alignment["historical_geometry"]
    need(geometry["tiff_window_xy"] == [0, 0, 1, 1], "Target window must be identity")
    rows = []
    for name in NAMES:
        g, meta, capture, saved = inputs[name], source[name], acquired[name], ready[name]
        need(g["verified"] and capture["metadata_structure_pass"] and registered[name]["historical_geometry_hypothesis"]["screen_pass"],
             f"Missing prior verification for {name}")
        need(meta["raf_sha256"] == capture["source_raf_sha256"] and meta["capture_dynamic_range"] == 100
             and meta["source_wb_fine_tune_raw"] == [0, 0], f"Source identity differs: {name}")
        need(capture["tiff"]["file"] == saved["reference"] and capture["tiff"]["sha256"] == saved["whole_tiff_sha256"],
             f"Acquisition reference differs: {name}")
        need(saved["working_wh"] == alignment["working_wh"] and capture["source_orientation"] == 8,
             f"Geometry differs: {name}")
        stem = Path(name).stem
        need(Path(g["file"]) == INPUTS / stem / "G.fjlrg", f"Unexpected G path: {name}")
        baseline = {"file": saved["reference"], "sha256": saved["whole_tiff_sha256"],
                    "working_sha256": saved["working_linear_rgb_sha256"]}
        variants = [baseline]
        if name == NAMES[0]:
            for variant in variation["six_saved_tiff_inputs"]:
                row = {"file": variant["file"], "sha256": variant["tiff_sha256"],
                       "working_sha256": variant["working_float32_sha256"]}
                if row["file"] == baseline["file"]:
                    need(row == baseline, "First-scene acquisition differs")
                else:
                    variants.append(row)
            need(len(variants) == 6, "Expected acquisition and five alternates")
        else:
            pair = repeats[name]
            need(pair["baseline"]["file"] == baseline["file"] and pair["baseline"]["sha256"] == baseline["sha256"],
                 f"Panel acquisition differs: {name}")
            variants.append({key: pair["repeat"][key] for key in ("file", "sha256")})
        need(len({row["file"] for row in variants}) == len({row["sha256"] for row in variants}) == len(variants),
             f"Duplicate repeat: {name}")
        for variant in variants:
            path = Path(variant["file"])
            need(path.is_relative_to(REFERENCES) and ".." not in path.parts and path.name == f"{stem}.tif",
                 f"Out-of-scope TIFF: {name}")
        rows.append({"name": name, "source_sha256": meta["raf_sha256"],
                     "source_wb_mode": meta["source_wb_mode"], "source_kelvin": meta["source_kelvin"],
                     "input": {key: g[key] for key in ("file", "container_sha256", "sidecar_sha256")},
                     "reference_variants": variants})

    bindings = {str(path.relative_to(ROOT)): sha(path) for path in files.values()}
    for filename in CODE:
        path = ROOT / "training" / filename
        bindings[str(path.relative_to(ROOT))] = sha(path)
    return {"schema": "dr100-reference-fixed-snapshot-plan-v1", "bindings": bindings,
            "purpose": "Quantify observed render-choice sensitivity of fixed-output mean linear-RGB L1 on the prior common geometry, with G as a fixed source-only diagnostic comparator.",
            "working_wh": alignment["working_wh"], "source_window_xy": geometry["source_window_xy"],
            "target_window_xy": geometry["tiff_window_xy"], "registration_limits": alignment["thresholds"],
            "wasm_sha256": manifest["wasm_sha256"], "scenes": rows,
            "selection": "The original acquisition is the fixed snapshot, selected before measuring G-reference discrepancies. Every previously verified alternate is included.",
            "decision_rule": "For two fixed outputs, an absolute L1 score difference strictly greater than twice the acquisition-to-alternate L1 bound preserves its ordering for the observed alternatives. Equal scene weighting uses the mean of the scene bounds. Report all pairwise distances, the actual G-score range and whether G discrepancy exceeds its reference sensitivity. Reapply existing registration limits to every variant.",
            "limits": "Observed variants only. CIEDE2000 changes are measured for G only. No bound on training response or future renders, no model or protected media access, and no role, conditioning, or admission decision.",
            "training_admission": False}


def checked_hash(path, expected):
    need(sha(path) == expected, f"Artifact changed: {path.relative_to(ROOT)}")


def rgb_hash(rgb):
    return sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def l1(a, b):
    return float(np.mean(np.abs(a.astype(np.float64) - b), dtype=np.float64))


def fixed_score(a, b):
    delta = np.concatenate([
        ciede2000(linear_srgb_to_lab(a[i:i+128]), linear_srgb_to_lab(b[i:i+128]))
        for i in range(0, a.shape[0], 128)
    ])
    need(np.isfinite(delta).all(), "Nonfinite CIEDE2000")
    return {"mean_linear_rgb_l1": l1(a, b), "mean_delta_e00": float(delta.mean()),
            "p95_delta_e00": float(np.percentile(delta, 95))}


def registration(a_feature, b, limits):
    tiles = R.tile_phase_shifts(a_feature, R.registration_feature(b))
    usable = [tile for tile in tiles if tile["usable"]]
    need(len(usable) >= limits["minimum_usable_tiles"], "Insufficient registration tiles")
    values = {"usable_tiles": len(usable),
              "median_abs_dx": float(np.median([abs(tile["dx"]) for tile in usable])),
              "median_abs_dy": float(np.median([abs(tile["dy"]) for tile in usable])),
              "p95_shift_norm": float(np.percentile([np.hypot(tile["dx"], tile["dy"]) for tile in usable], 95))}
    values["screen_pass"] = all(values[key] <= limits[limit] for key, limit in (
        ("median_abs_dx", "maximum_median_abs_dx"), ("median_abs_dy", "maximum_median_abs_dy"),
        ("p95_shift_norm", "maximum_p95_shift_norm")))
    return values


def measure_scene(scene, plan):
    width, height = plan["working_wh"]
    entry = scene["input"]
    path = ROOT / entry["file"]
    sidecar = V.sidecar_path(path)
    checked_hash(path, entry["container_sha256"])
    checked_hash(sidecar, entry["sidecar_sha256"])
    g = V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT,
                         expected_source_sha256=scene["source_sha256"], expected_wasm_sha256=plan["wasm_sha256"])
    need([g.width, g.height] == [width, height], "G working dimensions differ")
    need(g.provenance["source_wb_mode"] == scene["source_wb_mode"]
         and g.provenance["source_kelvin"] == scene["source_kelvin"]
         and g.provenance["capture_dynamic_range"] == 100
         and g.provenance["source_wb_fine_tune_raw"] == [0, 0], "G source metadata differs")
    source = R.zoom_resample(g.to_unit_float32(), plan["source_window_xy"])
    feature = R.registration_feature(source)
    variants, targets = [], []
    for ref in scene["reference_variants"]:
        tiff = ROOT / ref["file"]
        checked_hash(tiff, ref["sha256"])
        target = load_xraw_target_linear_matching(tiff, width, height)
        need(target.shape == source.shape and target.dtype == np.float32 and np.isfinite(target).all(), "Target format differs")
        fingerprint = rgb_hash(target)
        if "working_sha256" in ref:
            need(fingerprint == ref["working_sha256"], "Previously measured working pixels differ")
        # The previously selected reference window is the identity.
        targets.append(target)
        variants.append({**ref, "working_sha256": fingerprint, "registration": registration(feature, target, plan["registration_limits"]),
                         "fixed_g_score": fixed_score(source, target)})
        checked_hash(tiff, ref["sha256"])
    pairs = [{"variant_indices": [i, j], "mean_linear_rgb_l1": l1(targets[i], targets[j])}
             for i, j in combinations(range(len(targets)), 2)]
    baseline_bound = max(pair["mean_linear_rgb_l1"] for pair in pairs if pair["variant_indices"][0] == 0)
    score = variants[0]["fixed_g_score"]["mean_linear_rgb_l1"]
    for variant, target in zip(variants, targets, strict=True):
        distance = l1(targets[0], target)
        actual = abs(variant["fixed_g_score"]["mean_linear_rgb_l1"] - score)
        need(actual <= distance + 1e-12, "Fixed-score triangle inequality violated")
    checked_hash(path, entry["container_sha256"])
    checked_hash(sidecar, entry["sidecar_sha256"])
    return {"name": scene["name"], "aligned_source_working_sha256": rgb_hash(source),
            "variants": variants, "pairs": pairs,
            "acquisition_to_alternate_one_score_bound": baseline_bound,
            "acquisition_to_alternate_two_score_bound": 2 * baseline_bound,
            "any_observed_pair_one_score_bound": max(pair["mean_linear_rgb_l1"] for pair in pairs),
            "fixed_g_score_ranges": {key: [min(v["fixed_g_score"][key] for v in variants),
                                           max(v["fixed_g_score"][key] for v in variants)]
                                     for key in variants[0]["fixed_g_score"]},
            "g_discrepancy_exceeds_reference_sensitivity": score > baseline_bound}


def run(expected):
    plan, digest = read_json(PLAN, expected_sha=expected, committed=True)
    need(not RESULT.exists() and plan == prepare_plan(), "Frozen plan differs or result already exists")
    metric_error = self_test()
    rows = []
    for scene in plan["scenes"]:
        row = measure_scene(scene, plan)
        rows.append(row)
        print(scene["name"], len(row["variants"]), "one-score bound", row["acquisition_to_alternate_one_score_bound"], flush=True)
    count = sum(len(row["variants"]) for row in rows)
    pairs = sum(len(row["pairs"]) for row in rows)
    need(count == 22 and pairs == 23, "Unexpected variant or pair coverage")
    mean_bound = float(np.mean([row["acquisition_to_alternate_one_score_bound"] for row in rows]))
    registrations = sum(v["registration"]["screen_pass"] for row in rows for v in row["variants"])
    write_once(RESULT, {"schema": "dr100-reference-fixed-snapshot-result-v1", "plan_sha256": digest,
                        "runtime": {"numpy": np.__version__, "opencv": cv2.__version__, "tifffile": tifffile.__version__},
                        "metric_self_test_max_error": metric_error, "completed": True,
                        "coverage": {"scenes": len(rows), "tiffs": count, "pairs": pairs,
                                     "registration_screen_passes": registrations},
                        "equal_scene_weighted_one_score_bound": mean_bound,
                        "equal_scene_weighted_two_score_bound": 2 * mean_bound,
                        "max_scene_one_score_bound": max(row["acquisition_to_alternate_one_score_bound"] for row in rows),
                        "g_discrepancy_exceeds_sensitivity_scenes": sum(row["g_discrepancy_exceeds_reference_sensitivity"] for row in rows),
                        "rows": rows, "limits": plan["limits"], "training_admission": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    if args.command == "prepare":
        write_once(PLAN, prepare_plan())
        print("FIXED_SNAPSHOT_PLAN", sha(PLAN))
    else:
        need(bool(args.plan_sha), "Expected plan SHA required")
        run(args.plan_sha)
