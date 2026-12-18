"""Prospective working-scale diagnostics for the eight single-export DR100 scenes."""

import argparse
from hashlib import sha256
import json

import cv2
import numpy as np

from color_metrics import ciede2000, linear_srgb_to_lab
from target_tiff import load_xraw_target_linear_matching
from verify_dr100_candidate_repeats import (
    DIAG, ROOT, STAGE, NAMES, context, need, read_json, sha,
    verify_folder, verify_profile, verify_tiff,
)


PLAN = DIAG / "dr100-candidate-reference-panel-plan.json"
READINESS = DIAG / "dr100-candidate-reference-full-set-readiness.json"
SCREEN = DIAG / "dr100-candidate-reference-variation-screen-plan.json"
PANEL = NAMES[1:]


def metrics(a, b, caps, local_cap):
    need(a.shape == b.shape and a.ndim == 3 and a.shape[-1] == 3,
         "Working RGB dimensions differ")
    need(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite working RGB")
    delta = ciede2000(linear_srgb_to_lab(a), linear_srgb_to_lab(b))
    need(np.isfinite(delta).all(), "Nonfinite color difference")
    p95, p999 = np.percentile(delta, [95, 99.9], method="linear")
    values = {"mean": float(delta.mean()), "p95": float(p95), "p99_9": float(p999)}
    mask = (delta > local_cap).astype(np.uint8)
    components, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    y, x = np.unravel_index(np.argmax(delta), delta.shape)
    l1 = float(np.mean(np.abs(a - b), dtype=np.float64))
    return {
        "working_delta_e00": {**values, "max": float(delta.max())},
        "maximum_working_xy": [int(x), int(y)],
        "working_pixels_above_local_cap": int(mask.sum()),
        "largest_8_connected_above_cap_region_pixels": int(stats[1:, cv2.CC_STAT_AREA].max()) if components > 1 else 0,
        "coarse_working_screen_pass": all(values[key] <= limit for key, limit in caps.items()),
        "pointwise_working_screen_pass": bool(delta.max() <= local_cap),
        "one_score_linear_rgb_l1_shift_bound": l1,
        "two_score_linear_rgb_l1_shift_bound": 2 * l1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=PANEL)
    parser.add_argument("--ready", action="store_true", help="Check the single fresh destination")
    args = parser.parse_args()
    plan, plan_sha = read_json(PLAN, committed=True)
    need(tuple(plan["coverage"]) == PANEL and plan["fresh_pass"] == "pass-a", "Panel scope changed")
    need(plan["training_admission"] is False and plan["protected_access"] is False, "Scope changed")
    for path, digest in plan["bindings"].items():
        need(sha(ROOT / path) == digest, f"Panel binding changed: {path}")
    old_plan, _, rows, references, settings = context()
    readiness, _ = read_json(READINESS)
    screen, _ = read_json(SCREEN)
    rules = screen["working_comparison"]
    need(plan["caps"] == rules["screen_caps_delta_e00"] and plan["local_cap"] == rules["pixel_local_cap_delta_e00"],
         "Diagnostic limits changed")
    index = NAMES.index(args.name)
    row, reference, saved = rows[index], references[index], readiness["rows"][index]
    need(row["name"] == reference["name"] == saved["name"], "Reference row misaligned")
    repeat, repeat_profile = verify_folder(row, "pass-a", fresh=args.ready)
    if args.ready:
        print(json.dumps({"status": "fresh_destination_verified", "name": args.name, "plan_sha256": plan_sha}))
        return
    renderer, _ = read_json(STAGE / "panel-renderer-observation.json")
    need(renderer == {"schema": "dr100-panel-renderer-observation-v1", "plan_sha256": plan_sha,
                      "renderer": old_plan["renderer"], "observed_before_first_export": True},
         "Panel renderer observation missing or differs from plan")
    baseline = ROOT / saved["reference"]
    baseline_profile = ROOT / reference["output_profile"]["file"]
    need(verify_profile(baseline_profile, args.name, settings) == saved["output_profile_sha256"], "Baseline profile changed")
    baseline_info = verify_tiff(baseline, reference["tiff"], old_plan["icc_sha256"])
    need(baseline_info["sha256"] == saved["whole_tiff_sha256"] and baseline_info["rgb_strip_sha256"] == saved["rgb_strip_sha256"],
         "Baseline TIFF changed")
    need(not baseline.samefile(repeat) and repeat.stat().st_nlink == 1, "Fresh independent file required")
    repeat_profile_sha = verify_profile(repeat_profile, args.name, settings)
    repeat_info = verify_tiff(repeat, reference["tiff"], old_plan["icc_sha256"])
    width, height = saved["working_wh"]
    a = load_xraw_target_linear_matching(baseline, width, height)
    b = load_xraw_target_linear_matching(repeat, width, height)
    need(a.shape == (height, width, 3) and a.dtype == np.float32 and b.dtype == np.float32,
         "Unexpected working array format")
    need(sha256(np.ascontiguousarray(a).tobytes()).hexdigest() == saved["working_linear_rgb_sha256"],
         "Baseline working pixels differ from the saved verification")
    result = metrics(a, b, plan["caps"], plan["local_cap"])
    need(sha(baseline) == baseline_info["sha256"] and sha(repeat) == repeat_info["sha256"], "TIFF changed during comparison")
    print(json.dumps({"name": args.name, "plan_sha256": plan_sha, "baseline": baseline_info,
                      "repeat": {**repeat_info, "output_profile_sha256": repeat_profile_sha},
                      "native_exact_repeat": baseline_info["rgb_strip_sha256"] == repeat_info["rgb_strip_sha256"],
                      **result, "training_admission": False}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
