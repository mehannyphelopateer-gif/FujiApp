"""Freeze and qualify the complete authorized DR100 evaluation batch, locally.

Protected row-level metadata and source/target hashes remain under the ignored
checkpoint directory. Public receipts contain scope commitments and counts.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import tifffile

import fjlrg_v2 as V
import neutral_wb_domain_plan as N
import wb_alignment_metrics as W
import prepare_dr100_support_study as S
from cuban_exports import read_settings
from tiff_wb_header import read_wb_header


CODE = Path(__file__).resolve()
ROOT, DIAG = S.ROOT, S.DIAG
CAL = ROOT / "calibration-input"
OUTPUT = ROOT / "training/checkpoints/dr100-independent-validation"
PLAN = DIAG / "dr100-independent-validation-plan.json"
READINESS = DIAG / "dr100-independent-validation-readiness.json"
MANIFEST = CAL / "phase4-dr100eval-manifest.json"
PATHS = CAL / "phase4-dr100eval-paths.json"
EXIF = CAL / "phase4-dr100eval-exif.json"
CORPUS = CAL / "phase4-corpus-manifest.json"
BROWSER = CAL / "phase4-dr100eval-browser-export-report.json"
LEDGER = ROOT / "training/coordination/.local/dr100-approved-583-capture-ledger.json"
PRIOR = DIAG / "dr100-candidate-documented-gap-clearance.json"
CLEARANCE = DIAG / "dr100-candidate-all-protected-scope-clearance.json"
TARGET_CHECK = DIAG / "dr100eval-target-check.json"
INCUMBENT = DIAG / "dr100eval-results.json"
ROUTE_PLAN = DIAG / "dr100-support-identity-routing-plan.json"
ROUTE_VERIFY = DIAG / "dr100-support-identity-routing-verification.json"
ROUTE_REPORT = ROOT / "training/runs/dr100-support-identity-routing-report.json"
PROFILES = DIAG / "wb-alignment-report.json"
METADATA = OUTPUT / "metadata.json"
QUALIFIED = OUTPUT / "qualified-input-manifest.json"
RENDER_SETTINGS = {"FilmMode": 0, "DevelopmentDynamicRange": 100, "ColorSpace": 1,
                   "HighlightTone": 0, "ShadowTone": 0, "Saturation": 0, "Sharpness": 3,
                   "ColorChromeEffect": 0, "ColorChromeFXBlue": 0, "NoiseReduction": 0, "Clarity": 0,
                   "GrainEffectRoughness": 0, "GrainEffectSize": 0, "WBFineTune": [0, 0]}


def read(path):
    return S.read_json(path)[0]


def scope_fingerprint():
    return sha256(b"dr100Eval-scope-v1\0" + b"\0".join(path.read_bytes() for path in (MANIFEST, PATHS, EXIF))).hexdigest()


def final_inventory():
    rows = read(CORPUS)["tiers"]["finalHeldOut"]["scenes"]
    shoots = [row["shoot"] for row in rows if isinstance(row.get("shoot"), str)]
    return {"reserved_scenes": len(rows), "sessions": len({row["sessionIndex"] for row in rows}),
            "assigned_shoot_folders": len(shoots), "existing_canonical_tiff_paths": sum((CAL / shoot / "xraw-phase3.tiff").is_file() for shoot in shoots),
            "pair_ready_flags": sum(bool(row.get("pairReady")) for row in rows),
            "scope": "Metadata and canonical path availability only; no final-held-out photo was opened or scored."}


def design():
    prior = S.read_committed(PRIOR)
    cleared = S.read_committed(CLEARANCE)
    cp = prior["protected_attestation"]
    S.need(cp["scope"] == "dr100Eval accepted attempt" and cp["opaque_scope_version"] == scope_fingerprint(), "Protected roster commitment differs")
    S.need(cleared["data_boundary_status"] == "pass_for_exact_candidate_manifest_and_all_five_protected_scope_versions", "Protected clearance differs")
    route_plan = S.read_committed(ROUTE_PLAN)
    route_verification = S.read_committed(ROUTE_VERIFY)
    route_report = S.read_committed(ROUTE_REPORT, route_verification["report_sha256"])
    S.need(route_verification["verified"] and route_verification["internal_screen_passed"] and route_verification["plan_sha256"] == S.sha(ROUTE_PLAN)
           and route_report["completed"] and route_plan["seeds"] == list(S.SEEDS), "Routing qualification differs")
    original = S.read_committed(INCUMBENT)
    targets = S.read_committed(TARGET_CHECK)
    browser = read(BROWSER)
    manifest, paths, exif = (read(path) for path in (MANIFEST, PATHS, EXIF))
    names = {row["filename"] for row in manifest}
    S.need(len(manifest) == len(names) == len(paths) == len(exif) == 20 and all(row["tier"] == "dr100Eval" for row in manifest)
           and names == {Path(path).name for path in paths} == {row["name"] for row in exif}
           == {row["name"] for row in targets["rows"]} == set(original["per_scene"]), "Complete held-out roster differs")
    S.need(browser["manifestSha256"] == S.sha(MANIFEST) and targets["passed"] and not targets["excluded_frames"]
           and not original["batch_short"] and not original["excluded_frames"], "Existing DR100 reference qualification differs")
    files = [CODE, MANIFEST, PATHS, EXIF, CORPUS, BROWSER, LEDGER, PRIOR, CLEARANCE, TARGET_CHECK, INCUMBENT,
             ROUTE_PLAN, ROUTE_VERIFY, ROUTE_REPORT, S.PARENT, S.PLAN, S.INPUT_MANIFEST, PROFILES,
             ROOT / "docs/phase4-scene-adaptive-scope.md", ROOT / "docs/phase3-export-protocol.md",
             ROOT / "scripts/read-dr100-independent-metadata.mjs", ROOT / "scripts/lib/raf-training-candidate-metadata.mjs",
             ROOT / "scripts/lib/raf-wb-coefficients.mjs", ROOT / "scripts/lib/decode-dr100-candidate-g.mjs",
             ROOT / "scripts/lib/fjlrg-v2.mjs"]
    files.extend(ROOT / "training" / name for name in ("prepare_dr100_support_study.py", "neutral_wb_domain_plan.py", "wb_alignment_metrics.py",
                                                        "fjlrg_v2.py", "tiff_wb_header.py", "cuban_exports.py", "target_tiff.py"))
    files.extend(ROOT / "node_modules/libraw-wasm/dist" / name for name in ("index.js", "worker.js", "libraw.js", "libraw.wasm"))
    original_thresholds = original["thresholds"]
    return {"schema": "dr100-independent-validation-plan-v1", "scope": "dr100Eval",
            "scope_version": scope_fingerprint(), "bindings": {S.relative(path): S.sha(path) for path in files},
            "routing_plan_sha256": S.sha(ROUTE_PLAN), "support_execution_sha256": route_plan["execution_sha256"],
            "endpoint_fingerprints": route_plan["endpoints"], "seeds": list(S.SEEDS), "expected_scenes": 20,
            "scope_limits": "Complete previously scored Round 11 DR100 benchmark, separated from current training and design. User-approved single-session historical deviation remains; no untouched or multi-session acceptance claim. FinalHeldOut and other protected tiers are not scored by this plan.",
            "final_heldout_availability": final_inventory(),
            "input_contract": "Existing source-only G/W/P policy, true-linear v2 G for identity; exact repeats and stored-byte verification. Unsupported source families refuse rather than fall back. Only an actually represented, qualified branch can be evaluated.",
            "reference_contract": "Original hash-bound output-DR100 Provia acquisition TIFFs with prescribed neutral settings and matching source WB. Full working grid, historical oriented linear area resize, no target-derived alignment or replacement. Fixed snapshots.",
            "required_reference_settings": RENDER_SETTINGS,
            "numeric_screen": {**original_thresholds, "min_measurable_all": 10, "min_measurable_per_iso": 3,
                               "low_iso_max": 200, "high_iso_min": 1600, "expected_low_iso": 10, "expected_high_iso": 10,
                               "zero_linear_l1_regressions_vs_as_shot_identity": True,
                               "mean_l1_strictly_below_incumbent": True,
                               "mean_delta_e00_strictly_below_incumbent": True,
                               "all_seeds_required": True},
            "incumbent": "Currently selected R11 seed 42, its verified old as-shot input domain and identical acquisition TIFFs. Compare actual system errors; freeze archived incumbent L1 as a crosscheck. No model chosen using protected scores.",
            "criteria_origin": "Inherited DR100 midtone, high-ISO, frame-signed, coverage and zero-regression criteria. The current incumbent is the system-level comparator for L1 and mean CIEDE2000. Browser/runtime parity is a subsequent requirement if numerical validation passes.",
            "wb_screen": "Report policy coverage. The five internal routed WB criteria require both identity and treated scenes; an identity-only roster cannot establish treated-branch generalization.",
            "scope_authorization": "User explicitly requested independent held-out validation and completion. No retraining or app integration."}


def load_plan(expected):
    plan = S.read_committed(PLAN, expected)
    S.need(plan == design(), "Independent validation plan or evidence changed")
    return plan


def prepare_inputs(plan, plan_sha):
    S.need(not QUALIFIED.exists() and not READINESS.exists(), "Readiness already recorded")
    captured = read(METADATA)
    S.need(captured["schema"] == "dr100-independent-metadata-v1" and captured["plan_sha256"] == plan_sha and len(captured["rows"]) == 20, "Metadata intake differs")
    prior_rows = {r["name"]: r for r in read(EXIF)}
    targets = {r["name"]: r for r in S.read_committed(TARGET_CHECK)["rows"]}
    previous = S.read_committed(INCUMBENT)["per_scene"]
    browser = {r["filename"]: r for r in read(BROWSER)["records"]}
    profiles = N.validate_frozen_profiles(S.read_committed(PROFILES)["profiles"])
    ledger = read(LEDGER)
    S.need(len(ledger["approved_rows"]) == 583 and len(ledger["candidate_rows"]) == 9, "Source ledger coverage differs")
    forbidden = {r["raf_sha256"] for r in ledger["approved_rows"] + ledger["candidate_rows"]}
    seen = set()
    rows = []
    for i, row in enumerate(captured["rows"], 1):
        name = row["name"]
        S.need(row["case_id"] == f"case-{i:02d}" and row["raf_sha256"] not in forbidden | seen and S.sha(ROOT / row["path"]) == row["raf_sha256"],
               "Protected source overlaps or changed")
        seen.add(row["raf_sha256"])
        meta, old = row["metadata"], prior_rows[name]
        ex, fuji, wb = meta["exif"], meta["fuji"], meta["wb"]
        S.need(ex["model"] == old["model"] == "X100VI" and ex["dateTimeOriginal"] == old["dateTimeOriginal"]
               and ex["iso"] == old["iso"] and fuji["developmentDynamicRange"] == 100 and fuji["autoDynamicRange"] is None
               and fuji["exposureCount"] == 1 and all(fuji[k] in (None, 0) for k in ("dRangePriority", "dRangePriorityAuto", "dRangePriorityFixed")),
               "Fixed DR100 source metadata differs")
        ft = wb["whiteBalanceFineTuneRaw"]
        S.need(isinstance(ft, dict) and set(ft) == {"red", "blue"}, "Source fine tune unavailable")
        source = {"source_wb_mode": wb["whiteBalanceModeRaw"], "source_kelvin": wb["colorTemperatureKelvinRaw"] if wb["whiteBalanceModeRaw"] == 4080 else None,
                  "source_wb_fine_tune_raw": [ft["red"], ft["blue"]], "cam_mul": wb["asShotCamMul"], "auto_rgbg": wb["autoRgbg"]}
        S.need(source["source_wb_mode"] == int(old["fuji"]["WhiteBalance"].split()[0]), "Source WB mode differs")
        policy = W.propose_policy(source, profiles)
        spec = N.KINDS.get(policy["basis"])
        kind = spec["kind"] if spec else "unsupported"
        if kind == "P":
            S.need(source["source_wb_mode"] == 4080 and source["source_kelvin"] == 6600 and source["source_wb_fine_tune_raw"] == [20, -60], "Unqualified P primitive")
        path = CAL / row["shoot"] / "xraw-phase4-dr100eval.tiff"
        digest = S.sha(path)
        S.need(digest == targets[name]["target_tiff_sha256"] == previous[name]["target_tiff_sha256"], "Held-out target bytes changed")
        settings = read_settings(path)
        header = read_wb_header(path)
        setting_matches = {key: settings.get(key) == value for key, value in plan["required_reference_settings"].items()}
        setting_matches["source_WB_mode"] = header["WhiteBalance"] == source["source_wb_mode"]
        setting_matches["source_Kelvin"] = header["ColorTemperature"] == source["source_kelvin"]
        setting_matches["capture_time"] = settings.get("DateTimeOriginal") == ex["dateTimeOriginal"]
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            orientation = int(page.tags["Orientation"].value)
            setting_matches["16bit_RGB"] = page.bitspersample == 16 and page.samplesperpixel == 3 and int(page.photometric) == 2
        target_ok = all(setting_matches.values())
        rows.append({"case_id": row["case_id"], "name": name, "shoot": row["shoot"], "path": row["path"], "raf_sha256": row["raf_sha256"],
                     "iso": ex["iso"], "capture_dynamic_range": 100, "capture_DR_origin": "DevelopmentDynamicRange",
                     **source, "kind": kind, "policy_basis": policy["basis"], "policy_supported": bool(spec),
                     "options": V.canonical_options(V.CONTRACT_ASSHOT, source["cam_mul"]),
                     "target": {"file": S.relative(path), "sha256": digest, "settings_checks": setting_matches, "orientation": orientation, "qualified": target_ok},
                     "legacy_input": {"file": browser[name]["output"], "sha256": browser[name]["sha256"], "working_wh": [browser[name]["width"], browser[name]["height"]]}})
        print("HELDOUT_REFERENCE_CHECKED", i, 20, flush=True)
    summary = dict(Counter(r["kind"] for r in rows))
    qualified = all(r["target"]["qualified"] and r["policy_supported"] for r in rows)
    S.write_once(QUALIFIED, {"schema": "dr100-independent-qualified-input-manifest-v1", "plan_sha256": plan_sha,
                             "wasm_sha256": plan["bindings"]["node_modules/libraw-wasm/dist/libraw.wasm"],
                             "capture_DR_annotation": "fixed DR100 from independently verified held-out DevelopmentDynamicRange; evaluation only",
                             "rows": rows, "all_references_and_source_policies_qualified": qualified})
    bad_settings = Counter(k for r in rows for k, v in r["target"]["settings_checks"].items() if not v)
    receipt = {"schema": "dr100-independent-validation-readiness-v1", "plan_sha256": plan_sha,
               "scope_version": plan["scope_version"], "local_metadata_sha256": S.sha(METADATA), "local_qualified_manifest_sha256": S.sha(QUALIFIED),
               "source_count": len(rows), "source_sha256_disjoint_from_583_approved_and_nine_candidates": True,
               "target_hashes_match_original_acceptance_records": len(rows), "target_settings_qualified": sum(r["target"]["qualified"] for r in rows),
               "target_settings_failure_counts": dict(bad_settings), "source_policy_counts": summary,
               "iso_counts": {"low": sum(r["iso"] <= 200 for r in rows), "high": sum(r["iso"] >= 1600 for r in rows)},
               "ready_for_input_capture": qualified, "final_heldout_availability": plan["final_heldout_availability"],
               "scope": "Metadata and file integrity only. Detailed protected records remain local."}
    S.write_once(READINESS, receipt)
    print("INDEPENDENT_READINESS", S.sha(READINESS), "qualified", qualified, "policy_counts", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "qualify"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    if args.command == "design":
        S.write_once(PLAN, design())
        print("DR100_INDEPENDENT_PLAN", S.sha(PLAN), flush=True)
    else:
        S.need(bool(args.plan_sha), "Plan SHA required")
        prepare_inputs(load_plan(args.plan_sha), args.plan_sha)
