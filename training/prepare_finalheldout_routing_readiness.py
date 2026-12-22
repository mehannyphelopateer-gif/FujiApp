"""Plan complete final-held-out reference preparation using only metadata.

This command never decodes RAF/TIFF pixels or evaluates the held-out tier.
The detailed source and acquisition inventory remains local.
"""

import argparse
from collections import Counter
from pathlib import Path

import tifffile

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S


CODE = Path(__file__).resolve()
PLAN = P.DIAG / "final-heldout-routing-readiness-plan.json"
REPORT = P.DIAG / "final-heldout-routing-readiness.json"
METADATA = P.OUTPUT / "final-heldout-metadata.json"
PRIVATE = P.OUTPUT / "final-heldout-reference-inventory.json"


def design():
    proof = S.read_committed(P.CLEARANCE)
    scope = next(row for row in proof["protected_scopes"] if row["scope"] == "finalHeldOut")
    S.need(scope["source_sha256_separation"] == "pass" and scope["minimum_capture_gap_strictly_greater_than_three_hours"] == "pass", "Protected scope clearance differs")
    roster = P.read(P.CORPUS)["tiers"]["finalHeldOut"]["scenes"]
    S.need(len(roster) == len({r["name"] for r in roster}) == 94 and {r["trip"] for r in roster} == {"Egypt"}, "Reserved roster differs")
    files = [CODE, P.CORPUS, P.CLEARANCE, P.PROFILES, P.LEDGER, P.PLAN,
             P.ROOT / "scripts/read-finalheldout-routing-metadata.mjs", P.ROOT / "scripts/lib/raf-training-candidate-metadata.mjs",
             P.ROOT / "scripts/lib/raf-wb-coefficients.mjs", P.ROOT / "training/wb_alignment_metrics.py",
             P.ROOT / "training/neutral_wb_domain_plan.py", P.ROOT / "training/tiff_wb_header.py", P.ROOT / "training/cuban_exports.py"]
    return {"schema": "final-heldout-routing-readiness-plan-v1", "scope_version": scope["opaque_scope_version"],
            "bindings": {S.relative(path): S.sha(path) for path in files}, "roster_count": 94,
            "scope": "Complete reserved final-held-out roster, metadata, source hashes and existing TIFF headers only. Determine source policy coverage and reference acquisition needs; no held-out pixel decoding, fitting, scoring or release gate consumption.",
            "reference_settings": P.RENDER_SETTINGS, "authorization": "User requested independent held-out validation. The incomplete final set needs preparation before any evaluation."}


def classify(row, profiles):
    meta = row["metadata"]
    if meta is None:
        return {"kind": "unresolved", "capture_dr": None, "source": None}
    wb, ex, fuji = meta["wb"], meta["exif"], meta["fuji"]
    dev, auto = fuji["developmentDynamicRange"], fuji["autoDynamicRange"]
    dr = dev if auto is None or dev == auto else auto if dev is None else None
    if dr not in (100, 200, 400) or ex["model"] != "X100VI" or fuji["exposureCount"] not in (None, 1) or any(fuji[key] not in (None, 0) for key in ("dRangePriority", "dRangePriorityAuto", "dRangePriorityFixed")):
        return {"kind": "unresolved", "capture_dr": None, "source": None}
    ft = wb["whiteBalanceFineTuneRaw"]
    if not isinstance(ft, dict) or set(ft) != {"red", "blue"}:
        return {"kind": "unresolved", "capture_dr": dr, "source": None}
    source = {"source_wb_mode": wb["whiteBalanceModeRaw"], "source_kelvin": wb["colorTemperatureKelvinRaw"] if wb["whiteBalanceModeRaw"] == 4080 else None,
              "source_wb_fine_tune_raw": [ft["red"], ft["blue"]], "cam_mul": wb["asShotCamMul"], "auto_rgbg": wb["autoRgbg"]}
    try:
        policy = P.W.propose_policy(source, profiles)
        spec = P.N.KINDS.get(policy["basis"])
        kind = spec["kind"] if spec else "unsupported"
        if kind == "P" and (source["source_wb_mode"], source["source_kelvin"], source["source_wb_fine_tune_raw"]) != (4080, 6600, [20, -60]):
            kind = "unsupported"
    except ValueError:
        kind = "unresolved"
    return {"kind": kind, "capture_dr": dr, "source": source}


def report(plan, plan_sha):
    S.need(not REPORT.exists() and not PRIVATE.exists(), "Readiness already recorded")
    evidence = P.read(METADATA)
    S.need(evidence["plan_sha256"] == plan_sha and len(evidence["rows"]) == 94, "Final-held-out metadata coverage differs")
    profiles = P.N.validate_frozen_profiles(S.read_committed(P.PROFILES)["profiles"])
    ledger = P.read(P.LEDGER)
    forbidden = {r["raf_sha256"] for r in ledger["approved_rows"] + ledger["candidate_rows"]}
    seen, rows = set(), []
    for index, row in enumerate(evidence["rows"], 1):
        S.need(row["case_id"] == f"final-{index:03d}" and row["raf_sha256"] not in forbidden | seen, "Final-held-out source identity overlaps")
        seen.add(row["raf_sha256"])
        policy = classify(row, profiles)
        path = P.CAL / row["shoot"] / "xraw-phase3.tiff" if row["shoot"] else None
        target = {"present": bool(path and path.is_file()), "header_compatible": False}
        if target["present"]:
            target.update(file=S.relative(path), sha256=S.sha(path))
            try:
                settings, wb = P.read_settings(path), P.read_wb_header(path)
                checks = {key: settings.get(key) == value for key, value in plan["reference_settings"].items()}
                source = policy["source"]
                checks["source_metadata"] = source is not None
                if source is not None:
                    checks["source_WB_mode"] = wb["WhiteBalance"] == source["source_wb_mode"]
                    checks["source_Kelvin"] = wb["ColorTemperature"] == source["source_kelvin"]
                checks["capture_time"] = row["metadata"] is not None and settings.get("DateTimeOriginal") == row["metadata"]["exif"]["dateTimeOriginal"]
                with tifffile.TiffFile(path) as tif:
                    page = tif.pages[0]
                    checks["16bit_RGB"] = page.bitspersample == 16 and page.samplesperpixel == 3 and int(page.photometric) == 2
                target.update(header_compatible=all(checks.values()), checks=checks)
            except (ValueError, OSError, KeyError) as exc:
                target["header_error"] = str(exc)
        rows.append({"case_id": row["case_id"], "name": row["name"], "source_path": row["path"], "source_sha256": row["raf_sha256"],
                     "shoot": row["shoot"], "source_policy": policy, "target": target})
        if index % 10 == 0 or index == 94:
            print("FINAL_HELDOUT_READINESS", index, 94, flush=True)
    S.write_once(PRIVATE, {"schema": "final-heldout-reference-inventory-v1", "plan_sha256": plan_sha, "rows": rows})
    counts = Counter(row["source_policy"]["kind"] for row in rows)
    present = sum(row["target"]["present"] for row in rows)
    compatible = sum(row["target"]["header_compatible"] for row in rows)
    result = {"schema": "final-heldout-routing-readiness-v1", "plan_sha256": plan_sha, "scope_version": plan["scope_version"],
              "local_metadata_sha256": S.sha(METADATA), "local_inventory_sha256": S.sha(PRIVATE), "reserved_sources": len(rows),
              "all_source_hashes_disjoint_from_current_approved_and_candidate_pools": True,
              "source_policy_counts": dict(counts), "capture_DR_counts": {str(key): value for key, value in Counter(r["source_policy"]["capture_dr"] for r in rows).items()},
              "existing_tiffs": present, "existing_tiff_headers_compatible": compatible,
              "missing_tiffs": len(rows) - present, "existing_tiffs_needing_header_resolution_or_reexport": present - compatible,
              "qualified_pairs": 0, "full_reference_set_ready": False,
              "scope": "Source metadata and exact source hashes, existing TIFF header compatibility and byte fingerprints. Pixels and held-out scores remain unread. Compatible headers still need pair preparation and verified input contract."}
    S.write_once(REPORT, result)
    print("FINAL_HELDOUT_READINESS", S.sha(REPORT), "policy counts", dict(counts), "existing compatible", compatible, "missing", len(rows) - present, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "report"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    if args.command == "design":
        S.write_once(PLAN, design())
        print("FINAL_HELDOUT_PLAN", S.sha(PLAN), flush=True)
    else:
        S.need(bool(args.plan_sha), "Expected readiness plan SHA required")
        plan = S.read_committed(PLAN, args.plan_sha)
        S.need(plan == design(), "Final-held-out readiness scope changed")
        report(plan, args.plan_sha)
