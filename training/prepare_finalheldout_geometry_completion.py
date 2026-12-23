"""Metadata-only qualification for the alternate final-held-out geometry.

Preserve the original interrupted scoring plan and saved case bytes. No
protected target pixels, model calls, or saved individual metrics are read.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_routing_inputs as A
import run_finalheldout_routing_validation as E
import verify_finalheldout_references as T
import raf_crop_header as H
import raw_common_geometry as G


CODE = Path(__file__).resolve()
PLAN = P.DIAG / "final-heldout-geometry-readiness-plan.json"
REPORT = P.DIAG / "final-heldout-geometry-readiness.json"
PRIVATE_CHECKPOINTS = P.OUTPUT / "final-heldout-prior-score-checkpoints.json"
DECODER = P.OUTPUT / "final-heldout-decoder-geometry.json"
PRIVATE = P.OUTPUT / "final-heldout-qualified-geometry.json"
HISTORICAL = P.DIAG / "common-geometry-diagnostic-manifest.json"
HISTORICAL_REPORT = P.DIAG / "common-geometry-diagnostic-report.json"
HISTORICAL_PROOF = P.DIAG / "common-geometry-diagnostic-verification.json"


def history():
    m = S.read_committed(HISTORICAL)
    r = S.read_committed(HISTORICAL_REPORT)
    v = S.read_committed(HISTORICAL_PROOF)
    S.need(v["verified"] and v["manifest_sha256"] == S.sha(HISTORICAL) and v["report_sha256"] == S.sha(HISTORICAL_REPORT) and r["completed"] and r["diagnostic_screen_passed"], "Historical geometry proof differs")
    results = {row["name"]: row for row in r["rows"]}
    return [row for row in m["scenes"] if results[row["name"]]["diagnostic_screen_passed"]]


def prepare():
    original = S.read_committed(E.PLAN)
    input_plan, _, manifest, proofs, references = E.context()
    S.need(not E.REPORT.exists() and not E.PRIVATE.exists(), "Full score already exists")
    original_sha = S.sha(E.PLAN)
    history()
    rows = []
    sizes = Counter()
    for index, row in enumerate(manifest["rows"], 1):
        case = row["case_id"]
        seal_file = A.FOLDERS / case / "seal.json"
        S.need(S.sha(seal_file) == proofs[case]["seal_sha256"], "Input seal changed")
        seal = P.read(seal_file)
        sizes[tuple(seal["arms"]["G"]["native_size"])] += 1
        S.need(references[case]["orientation"] == references[case]["source_orientation"] == 8, "Unexpected orientation")
        saved = E.CASES / (case + ".json")
        S.need(saved.exists() == (index <= 50), "Interrupted score checkpoint coverage differs")
        if saved.exists():
            rows.append({"case_id": case, "sha256": S.sha(saved)})
    S.need(sizes == {(5178, 7752): 69, (5149, 7728): 25} and len(rows) == 50, "Observed geometry census differs")
    S.write_once(PRIVATE_CHECKPOINTS, {"original_score_plan_sha256": original_sha, "rows": rows})
    paths = [CODE, E.PLAN, E.P.ROOT / "training/run_finalheldout_routing_validation.py", A.PLAN, E.INPUT_PROOF, T.PUBLIC, HISTORICAL, HISTORICAL_REPORT, HISTORICAL_PROOF, E.ALIGN,
             P.ROOT / "scripts/read-finalheldout-geometry.mjs", P.ROOT / "scripts/lib/libraw-geometry-metadata.mjs", P.ROOT / "training/raf_crop_header.py", P.ROOT / "training/raw_common_geometry.py"]
    paths.extend(P.ROOT / "node_modules/libraw-wasm/dist" / name for name in ("index.js", "worker.js", "libraw.js", "libraw.wasm"))
    plan = {"schema": "final-heldout-geometry-readiness-plan-v1", "bindings": {S.relative(path): S.sha(path) for path in paths}, "input_plan_sha256": S.sha(A.PLAN), "local_input_manifest_sha256": input_plan["local_manifest_sha256"], "original_score_plan_sha256": original_sha, "local_prior_score_checkpoint_manifest_sha256": S.sha(PRIVATE_CHECKPOINTS), "original_score_cases_preserved": 50, "source_count": 94, "observed_native_geometry_counts": {"5178x7752": 69, "5149x7728": 25}, "scope": "The original score stopped after 50 identical-geometry cases at its hardcoded dimensions guard. No saved metric values were read to design this resolution. Check all source decoder geometry metadata and RAF crop descriptors against previously measured FIT anchors; preserve exact primary working-grid metrics, all targets, endpoints, and criteria. No target pixels or inference in this stage."}
    S.need(original["input_plan_sha256"] == plan["input_plan_sha256"], "Original input plan differs")
    S.write_once(PLAN, plan)
    print("FINAL_GEOMETRY_PLAN", S.sha(PLAN), flush=True)


def primary_tags(geometry):
    rows = [r["tags"] for r in geometry["directories"] if r["index"] == 0]
    S.need(len(rows) == 1, "Missing sole primary RAW geometry directory")
    return rows[0]


def verify():
    plan = S.read_committed(PLAN)
    for rel, digest in plan["bindings"].items():
        S.need(S.sha(P.ROOT / rel) == digest, "Bound geometry evidence changed")
    input_plan, _, manifest, proofs, refs = E.context()
    decoder = P.read(DECODER)
    S.need(decoder["completed"] and decoder["plan_sha256"] == S.sha(PLAN) and len(decoder["rows"]) == 94 and input_plan["local_manifest_sha256"] == plan["local_input_manifest_sha256"], "Decoder geometry evidence differs")
    historical = history()
    original = S.read_committed(E.PLAN)
    groups, records = {}, []
    for source, readback in zip(manifest["rows"], decoder["rows"], strict=True):
        case = source["case_id"]
        reference = refs[case]
        seal_path = A.FOLDERS / case / "seal.json"
        S.need(S.sha(seal_path) == proofs[case]["seal_sha256"], "Verified seal changed")
        seal = P.read(seal_path)
        native, working = seal["arms"]["G"]["native_size"], seal["arms"]["G"]["working_size"]
        g = readback["geometry"]
        S.need(readback["case_id"] == case and readback["source_sha256"] == source["raf_sha256"] and [g["width"], g["height"]] == native, "Source decoder geometry differs")
        raw = Path(source["path"])
        S.need(T.digest_file(raw) == source["raf_sha256"], "Original source changed")
        with raw.open("rb") as stream:
            metadata = H.read_raf_crop_header(stream)
        tags = primary_tags(metadata)
        orientation = reference["orientation"]
        matches = [anchor for anchor in historical if anchor["target_orientation"] == orientation and anchor["G_native_size"] == native and anchor["G_working_size"] == working and anchor["geometry"]["compression"] == metadata["compression"] and primary_tags(anchor["geometry"]) == tags and all(anchor["decoder_geometry"][k] == g[k] for k in G.GEOMETRY_KEYS)]
        S.need(matches, "No exact historical source geometry match")
        windows = G.common_sensor_windows(g, tags["raw_image_crop_top_left"], tags["raw_image_cropped_size"], orientation)
        S.need(all(anchor["hypothesis"] == windows for anchor in matches), "Historical source/target window differs")
        key = f"{native[0]}x{native[1]}"
        group = {"native_wh": native, "working_wh": working, "orientation": orientation, "source_window": windows["source_window"], "target_window": windows["target_window"], "historical_anchor_count": len(matches)}
        if native == original["geometry"]["expected_native_wh"]:
            S.need(group["source_window"] == original["geometry"]["fixed_source_window"] and group["target_window"] == [0, 0, 1, 1], "Original sensitivity window differs")
        if key in groups:
            S.need(groups[key] == group, "Multiple windows for the same source dimensions")
        else:
            groups[key] = group
        records.append({"case_id": case, "source_sha256": source["raf_sha256"], "input_seal_sha256": proofs[case]["seal_sha256"], "group": key, "metadata": tags, "decoder_geometry": g})
    counts = dict(Counter(row["group"] for row in records))
    S.need(counts == plan["observed_native_geometry_counts"], "Qualified geometry coverage differs")
    additional = min((row for row in records if row["group"] == "5149x7728"), key=lambda row: S.digest(["final-heldout-alternate-geometry-canary-v1", row["source_sha256"]]))["case_id"]
    S.write_once(PRIVATE, {"plan_sha256": S.sha(PLAN), "decoder_evidence_sha256": S.sha(DECODER), "groups": groups, "rows": records})
    S.write_once(REPORT, {"schema": "final-heldout-geometry-readiness-v1", "verified": True, "plan_sha256": S.sha(PLAN), "local_geometry_sha256": S.sha(PRIVATE), "local_prior_score_checkpoint_manifest_sha256": plan["local_prior_score_checkpoint_manifest_sha256"], "source_count": 94, "groups": groups, "group_counts": counts, "alternate_geometry_canary_case_id": additional, "scope": "Every source matched a previously measured FIT native/crop/decoder geometry and fixed common-rectangle hypothesis before the score resumes. Source metadata and hashes only; geometry match is not itself pixel registration acceptance. Original scoring criteria and all original inputs, endpoints and targets remain frozen."})
    print("FINAL_GEOMETRY_VERIFIED", S.sha(REPORT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    args = parser.parse_args()
    (prepare if args.command == "prepare" else verify)()
