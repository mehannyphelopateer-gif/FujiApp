"""Prepare a budget-matched DR100 follow-up and its nine fixed-snapshot pairs.

Metadata-only design, then candidate-only pair preparation. No model access or
training. The existing study is the frozen historical control.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

import fjlrg_v2 as V
import geometry_registration_metrics as R
from target_tiff import load_xraw_target_linear_matching
from verify_dr100_candidate_repeats import DIAG, ROOT, NAMES, need, read_json, sha


STUDY = "dr100-budget-matched-wb-support-v1"
PARENT_SHA = "d416942f282ec8d1fbe65fad6ad6a4e3c30d612d7938cc6052bc364885b018d0"
PARENT = DIAG / "neutral-wb-study-manifest.json"
PLAN = DIAG / "dr100-support-study-design.json"
RECEIPT = DIAG / "dr100-support-study-pair-readiness.json"
CACHE = ROOT / "training/checkpoints/dr100-support-study-pairs"
SNAPSHOT = DIAG / "dr100-candidate-reference-fixed-snapshot-plan.json"
SNAPSHOT_RESULT = DIAG / "dr100-candidate-reference-fixed-snapshot-result.json"
INPUT_MANIFEST = DIAG / "dr100-candidate-input-manifest.json"
PHASE_B = DIAG / "dr100-training-candidates-phaseB.json"
CLEARANCE = DIAG / "dr100-candidate-all-protected-scope-clearance.json"
OLD_PREFLIGHT = DIAG / "neutral-wb-study-preflight.json"
OLD_SMOKE = DIAG / "neutral-wb-study-smoke.json"
OLD_VERIFICATION = DIAG / "neutral-wb-study-verification.json"
OLD_REPORT = ROOT / "training/runs/neutral-wb-study-report.json"
SEEDS = (42, 43, 44)
ARMS = ("G", "neutral")
EPOCHS = 20
SLOTS = 455
REPLACEMENTS = 9


def read_committed(path, expected=None):
    return read_json(path, expected_sha=expected, committed=True)[0]


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def keyed(*parts):
    return digest([STUDY, *parts])


def relative(path):
    return str(path.relative_to(ROOT))


def write_once(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def strata(fit):
    groups = defaultdict(list)
    for row in fit:
        groups[(row["captureDynamicRange"], row["neutral_kind"])].append(row["name"])
    return dict(groups)


def quota(groups, count):
    """Largest-remainder allocation of the fixed number of historical slots."""
    total = sum(map(len, groups.values()))
    division = {group: divmod(count * len(names), total) for group, names in groups.items()}
    allocation = {group: pair[0] for group, pair in division.items()}
    remaining = count - sum(allocation.values())
    for group in sorted(groups, key=lambda key: (-division[key][1], key))[:remaining]:
        allocation[group] += 1
    need(sum(allocation.values()) == count and all(allocation[g] <= len(groups[g]) for g in groups),
         "Invalid stratified allocation")
    return allocation


def schedule(parent_orders, fit_names, groups, allocation, candidate_names, seed):
    """Replace exactly nine slots per epoch; rotate omissions at most once per old identity."""
    need(len(candidate_names) == REPLACEMENTS and len(set(candidate_names)) == REPLACEMENTS, "Candidate roster differs")
    selected = []
    for group, names in sorted(groups.items()):
        selected.extend(sorted(names, key=lambda name: (keyed("omit", seed, name), name))[:allocation[group]])
    selected.sort(key=lambda name: (keyed("epoch", seed, name), name))
    need(len(selected) == len(set(selected)) == EPOCHS * REPLACEMENTS, "Omissions are not unique")
    need(len(parent_orders) == EPOCHS and len(fit_names) == SLOTS, "Parent schedule shape changed")
    changes, orders = [], []
    for epoch, base in enumerate(parent_orders):
        need(len(base) == len(set(base)) == SLOTS and set(base) == set(fit_names), "Parent epoch roster differs")
        omitted = set(selected[epoch * REPLACEMENTS:(epoch + 1) * REPLACEMENTS])
        slots = [position for position, name in enumerate(base) if name in omitted]
        candidates = sorted(candidate_names, key=lambda name: (keyed("candidate-order", seed, epoch + 1, name), name))
        order = list(base)
        epoch_changes = []
        for position, candidate in zip(slots, candidates, strict=True):
            epoch_changes.append({"slot": position, "historical_name": base[position], "candidate_name": candidate})
            order[position] = candidate
        need(len(order) == len(set(order)) == SLOTS and set(order) == (set(fit_names) - omitted) | set(candidate_names),
             "Replacement schedule violates roster or budget")
        changes.append(epoch_changes)
        orders.append(order)
    visits = Counter(name for order in orders for name in order)
    need(all(visits[name] in (EPOCHS - 1, EPOCHS) for name in fit_names)
         and all(visits[name] == EPOCHS for name in candidate_names), "Unexpected update coverage")
    return {"replacements_by_epoch": changes, "order_sha256": digest(orders),
            "historical_updates": sum(visits[name] for name in fit_names),
            "candidate_updates": sum(visits[name] for name in candidate_names),
            "total_updates": sum(visits.values())}


def reconstruct_orders(plan, parent, seed):
    """Replay the frozen slot substitutions without reselecting any names."""
    need(seed in SEEDS, "Unknown study seed")
    frozen = plan["schedules"][str(seed)]
    candidate_names = {row["name"] for row in plan["candidates"]}
    fit_names = {row["name"] for row in parent["scenes"] if row["role"] == "fit"}
    orders, omitted = [], []
    for original, changes in zip(parent["orders"][str(seed)], frozen["replacements_by_epoch"], strict=True):
        need(len(original) == len(set(original)) == SLOTS and set(original) == fit_names, "Historical schedule differs")
        need(len(changes) == REPLACEMENTS and {change["candidate_name"] for change in changes} == candidate_names,
             "Candidate slots differ")
        order = list(original)
        positions = set()
        for change in changes:
            slot = change["slot"]
            need(type(slot) is int and 0 <= slot < SLOTS and slot not in positions
                 and original[slot] == change["historical_name"], "Historical slot changed")
            positions.add(slot)
            omitted.append(original[slot])
            order[slot] = change["candidate_name"]
        need(len(set(order)) == SLOTS, "Duplicate update identity")
        orders.append(order)
    need(len(orders) == EPOCHS and len(omitted) == len(set(omitted)) == EPOCHS * REPLACEMENTS
         and digest(orders) == frozen["order_sha256"], "Reconstructed schedule differs")
    return orders


def canaries(parent_rows, candidates):
    def choose(rows):
        need(bool(rows), "Canary group empty")
        return min(rows, key=lambda row: (keyed("canary", row["name"]), row["name"]))["name"]

    selected = [choose([row for row in parent_rows if row["role"] == role and row["neutral_kind"] == kind])
                for role in ("fit", "development") for kind in ("G", "W", "P")]
    dr100_dev = choose([row for row in parent_rows if row["role"] == "development" and row["captureDynamicRange"] == 100])
    if dr100_dev not in selected:
        selected.append(dr100_dev)
    selected.append(choose(candidates))
    return selected


def build_plan():
    parent = read_committed(PARENT, PARENT_SHA)
    parent_rows = parent["scenes"]
    fit = [row for row in parent_rows if row["role"] == "fit"]
    dev = [row for row in parent_rows if row["role"] == "development"]
    fit_names = [row["name"] for row in fit]
    old_names = {row["name"] for row in parent_rows}
    old_hashes = {row["inputs"]["G"]["source_raf_sha256"] for row in parent_rows}
    need(len(fit) == SLOTS and len(dev) == 116 and len(parent_rows) == len(old_names) == len(old_hashes) == 571,
         "Parent roster or identities changed")
    need(not ({row["session"] for row in fit} & {row["session"] for row in dev}), "Parent session overlap")
    need(parent["training"] == {"seeds": list(SEEDS), "epochs": EPOCHS, "lr": 0.001, "eta_min": 1e-5, "batch_size": 1},
         "Parent budget changed")
    need(Counter((row["captureDynamicRange"], row["neutral_kind"]) for row in dev) ==
         Counter({(400, "W"): 5, (400, "P"): 74, (200, "G"): 25, (100, "G"): 12}), "Development strata changed")

    for path in (OLD_PREFLIGHT, OLD_SMOKE):
        proof = read_committed(path)
        need(proof["passed"] and proof["manifest_sha256"] == PARENT_SHA, "Old preflight/smoke proof differs")
    old_verification = read_committed(OLD_VERIFICATION)
    old_report = read_committed(OLD_REPORT)
    need(old_verification["verified"] and old_verification["manifest_sha256"] == PARENT_SHA
         and old_verification["report_sha256"] == sha(OLD_REPORT) and old_verification["screen_passed"] is False
         and old_report["status"] == "complete" and old_report["screening"]["passed"] is False,
         "Historical control verification differs")
    old_evals = []
    for seed in SEEDS:
        for arm in ARMS:
            path = ROOT / f"training/runs/neutral-wb-study-seed{seed}-{arm}-eval.json"
            evaluation = read_committed(path)
            fingerprint = old_verification["endpoint_fingerprints"][f"{seed}/{arm}"]
            need(evaluation["manifest_sha256"] == PARENT_SHA and evaluation["seed"] == seed and evaluation["arm"] == arm
                 and evaluation["checkpoint_sha256"] == fingerprint["checkpoint_sha256"]
                 and sha(path) == fingerprint["eval_sha256"] and set(evaluation["scenes"]) == old_names,
                 "Historical evaluation differs")
            old_evals.append(path)

    snapshot = read_committed(SNAPSHOT)
    result = read_committed(SNAPSHOT_RESULT)
    manifest = read_committed(INPUT_MANIFEST)
    phase = read_committed(PHASE_B)
    clearance = read_committed(CLEARANCE)
    need(result["plan_sha256"] == sha(SNAPSHOT) and result["completed"]
         and result["coverage"] == {"scenes": 9, "tiffs": 22, "pairs": 23, "registration_screen_passes": 22},
         "Fixed-snapshot verification differs")
    need(snapshot["bindings"][relative(INPUT_MANIFEST)] == sha(INPUT_MANIFEST)
         and snapshot["bindings"][relative(CLEARANCE)] == sha(CLEARANCE)
         and clearance["data_boundary_status"] == "pass_for_exact_candidate_manifest_and_all_five_protected_scope_versions",
         "Candidate boundaries differ")
    need(phase["completed_phaseB"] and phase["metadata_supported_count"] == len(NAMES)
         and all(not doc["training_admission"] for doc in (manifest, phase, snapshot, result, clearance)), "Candidate status differs")
    records = (manifest["scenes"], phase["rows"], snapshot["scenes"], result["rows"])
    need(all(tuple(row["name"] for row in rows) == NAMES for rows in records), "Candidate evidence roster differs")
    candidates = []
    for source, metadata, pair, measured in zip(*records, strict=True):
        name = source["name"]
        decision = metadata["decision"]
        need(metadata["metadata_valid"] and source["raf_sha256"] == metadata["raf_sha256"] == pair["source_sha256"]
             and source["raf_sha256"] not in old_hashes and name not in old_names
             and decision["capture_dynamic_range"] == source["capture_dynamic_range"] == 100
             and decision["capture_DR_origin"] == "Auto resolved, not fixed"
             and decision["policy_supported"] and decision["neutral_kind_candidate"] == "G"
             and source["source_wb_fine_tune_raw"] == [0, 0], f"Candidate metadata differs: {name}")
        acquisition = pair["reference_variants"][0]
        proof = measured["variants"][0]
        need(all(proof[key] == value for key, value in acquisition.items()) and proof["registration"]["screen_pass"],
             f"Acquisition proof differs: {name}")
        candidates.append({"name": name, "source_sha256": source["raf_sha256"], "source_iso": source["iso"],
                           "source_wb_mode": source["source_wb_mode"], "source_kelvin": source["source_kelvin"],
                           "resolved_capture_dr": 100, "capture_dr_origin": decision["capture_DR_origin"], "neutral_kind": "G",
                           "input": pair["input"], "reference": acquisition,
                           "aligned_input_working_sha256": measured["aligned_source_working_sha256"],
                           "target_working_sha256": proof["working_sha256"]})
    need(len({row["source_sha256"] for row in candidates}) == len(NAMES), "Candidate source duplicate")
    groups = strata(fit)
    need({group: len(names) for group, names in groups.items()} == {(400, "W"): 256, (400, "P"): 166, (200, "W"): 32, (200, "G"): 1},
         "Historical FIT strata changed")
    allocation = quota(groups, EPOCHS * REPLACEMENTS)
    schedules = {str(seed): schedule(parent["orders"][str(seed)], fit_names, groups, allocation, NAMES, seed) for seed in SEEDS}

    paths = [PARENT, OLD_PREFLIGHT, OLD_SMOKE, OLD_VERIFICATION, OLD_REPORT, *old_evals, SNAPSHOT, SNAPSHOT_RESULT,
             INPUT_MANIFEST, PHASE_B, CLEARANCE, Path(__file__).resolve()]
    paths.extend(ROOT / "training" / file for file in (
        "fjlrg_v2.py", "target_tiff.py", "geometry_registration_metrics.py", "verify_dr100_candidate_repeats.py",
        "neutral_wb_study_data.py", "run_neutral_wb_study.py", "matched_gamma_data.py", "provia_color_pilot.py",
        "color_metrics.py", "model.py", "verify_neutral_wb_study.py", "eval_neutral_wb_study.py",
    ))
    return {"schema": STUDY, "bindings": {relative(path): sha(path) for path in paths},
            "purpose": "Internal exploratory test of substituting nine low-ISO auto-resolved DR100 captures for nine historical update slots per epoch, with the same update budget in both WB domains.",
            "historical_control": {"manifest_sha256": PARENT_SHA, "fit_sources": 455, "development_sources": 116,
                                   "original_screen_passed": False, "original_screen_preserved": True},
            "comparison": {"seeds": list(SEEDS), "arms": list(ARMS), "new_runs": 6, "historical_runs": 6,
                           "unique_historical_fit_sources": 455, "additional_candidate_sources": 9,
                           "epochs": EPOCHS, "updates_per_epoch": SLOTS, "updates_per_run": EPOCHS * SLOTS,
                           "replacement_slots_per_epoch": REPLACEMENTS, "development_sources": 116,
                           "candidate_training_slots_only": True},
            "model_config": parent["model_config"], "training": parent["training"],
            "initial_state_sha256": parent["initial_state_sha256"], "expected_training_environment": parent["environment"],
            "optimisation": {"loss": "linear_l1_mean", "optimizer": "Adam", "betas": [0.9, 0.999],
                             "eps": 1e-8, "weight_decay": 0.0, "schedule": "cosine, step once per epoch",
                             "initialization": "fresh seeded state, identical digest to historical control",
                             "other": "Same forward, guide, precision and regularization as the historical study; no augmentation or early stopping. Candidate preprocessing is specified in geometry."},
            "condition_assumption": "For the proposed study only, interpret resolved capture DR as the existing model condition: log2(100/100)/2 = 0.0. Auto resolution is recorded and is not evidence of fixed-DR or high-ISO equivalence.",
            "geometry": {"historical_pairs": "unchanged", "candidate_source_window_xy": snapshot["source_window_xy"],
                         "candidate_target_window_xy": snapshot["target_window_xy"], "candidate_working_wh": snapshot["working_wh"],
                         "scope": "Candidate common-grid geometry is part of the substituted data package; both WB arms use identical candidate inputs and targets."},
            "wasm_sha256": snapshot["wasm_sha256"], "candidates": candidates,
            "replacement_allocation_by_stratum": [{"capture_dr": group[0], "neutral_kind": group[1],
                                                    "historical_sources": len(groups[group]), "omitted_updates_per_seed": allocation[group]}
                                                   for group in sorted(groups)],
            "selection_rule": "Largest-remainder allocation proportional to historical capture-DR/WB strata. Within each seed/stratum choose unique historical names by salted metadata hash, distribute over epochs by a second salted hash, replace their original slots by a salted per-epoch ordering of all nine candidates. No scene scores enter selection.",
            "schedules": schedules,
            "evaluation": {"endpoint_epoch": EPOCHS, "all_seeds": True, "device": "cpu", "metric": "provia_color_pilot.dev_metrics",
                           "primary": "Report per-seed mean CIEDE2000 on the 12 frozen DR100 development scenes, new minus historical separately for G and neutral, and the change in neutral-minus-G difference. Repeatable DR100 neutral retention improvement requires neutral absolute error and neutral-minus-G difference both decrease in each seed. Report all effects even on failure.",
                           "secondary": "Reapply the original five numerical screen criteria prospectively to the new paired WB comparison. Report DR200/DR400 and identity/treated strata, scene p95 and unclamped linear L1, and per-scene paired values. Historical result remains FAIL (4/5).",
                           "screen": parent["screen"], "canary_names": canaries(parent_rows, candidates),
                           "canary_tolerances": {"mean_dE00": 1e-5, "p95_dE00": 1e-4, "linear_l1_unclamped": 1e-7},
                           "fit_metrics": "Report new candidate scenes and metadata-selected historical FIT canaries separately as in-sample diagnostics.",
                           "completion": "All six new endpoints are required at the fixed budget; no early stopping, seed selection, or model promotion."},
            "limits": "Known development results informed the follow-up question; the same development split is internal, not independent acceptance. Substitution changes scene content, session, ISO, capture DR, and candidate geometry together. Frozen acquisition TIFFs are identical across arms, with no inference about training-response invariance across alternate renders. No protected media or app changes.",
            "training_admission": False, "pair_cache_purpose": "Preparation and read-only data preflight only"}


def load_plan(expected):
    plan = read_committed(PLAN, expected)
    need(plan == build_plan(), "Design or bound evidence changed")
    parent = read_committed(PARENT, PARENT_SHA)
    for seed in SEEDS:
        reconstruct_orders(plan, parent, seed)
    return plan


def fingerprint(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def checked(path, expected):
    need(sha(path) == expected, f"Artifact changed: {relative(path)}")


def derive_pair(candidate, plan):
    entry = candidate["input"]
    path = ROOT / entry["file"]
    side = V.sidecar_path(path)
    reference = ROOT / candidate["reference"]["file"]
    need(path == ROOT / "training/checkpoints/dr100-candidate-inputs" / Path(candidate["name"]).stem / "G.fjlrg"
         and reference == ROOT / "calibration-input/dr100-candidate-references" / f"{Path(candidate['name']).stem}.tif",
         "Candidate path escaped its acquisition scope")
    checks = [(path, entry["container_sha256"]), (side, entry["sidecar_sha256"]), (reference, candidate["reference"]["sha256"])]
    for file, expected in checks:
        checked(file, expected)
    frame = V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT,
                            expected_source_sha256=candidate["source_sha256"], expected_wasm_sha256=plan["wasm_sha256"])
    provenance = frame.provenance
    need(provenance["capture_dynamic_range"] == 100 and provenance["source_wb_fine_tune_raw"] == [0, 0]
         and provenance["capture_dynamic_range_source"] == "frozen DR100 reference-candidate metadata: Auto resolved100; no training admission"
         and provenance["source_wb_mode"] == candidate["source_wb_mode"] and provenance["source_kelvin"] == candidate["source_kelvin"],
         "Candidate G provenance changed")
    width, height = plan["geometry"]["candidate_working_wh"]
    need([frame.width, frame.height] == [width, height] and plan["geometry"]["candidate_target_window_xy"] == [0, 0, 1, 1], "Geometry differs")
    source = R.zoom_resample(frame.to_unit_float32(), plan["geometry"]["candidate_source_window_xy"])
    target = load_xraw_target_linear_matching(reference, width, height)
    for array, expected in ((source, candidate["aligned_input_working_sha256"]), (target, candidate["target_working_sha256"])):
        need(array.dtype == np.float32 and array.shape == (height, width, 3) and np.isfinite(array).all()
             and fingerprint(array) == expected, "Derived pixels differ from completed snapshot diagnostic")
    need(0 <= source.min() <= source.max() <= 1, "Aligned input outside unit range")
    for file, expected in checks:
        checked(file, expected)
    return source, target


def verify_cache(plan, directory):
    need(directory.is_dir() and directory.resolve(strict=True) == directory, "Missing or aliased pair directory")
    need({path.name for path in directory.iterdir()} == {Path(name).stem for name in NAMES}, "Unexpected cache scene coverage")
    width, height = plan["geometry"]["candidate_working_wh"]
    rows = []
    for candidate in plan["candidates"]:
        folder = directory / Path(candidate["name"]).stem
        need(folder.is_dir() and {path.name for path in folder.iterdir()} == {"input.npy", "target.npy"}, "Pair artifact coverage differs")
        row = {"name": candidate["name"], "source_sha256": candidate["source_sha256"]}
        for file, key in (("input.npy", "aligned_input_working_sha256"), ("target.npy", "target_working_sha256")):
            path = folder / file
            before = sha(path)
            array = np.load(path, allow_pickle=False)
            need(array.dtype == np.float32 and array.shape == (height, width, 3) and np.isfinite(array).all()
                 and fingerprint(array) == candidate[key] and sha(path) == before, f"Pair fingerprint differs: {path.name}")
            row[file.removesuffix(".npy")] = {"file": relative(CACHE / folder.name / file), "sha256": before, "working_sha256": candidate[key]}
        rows.append(row)
    return rows


def prepare_pairs(plan, plan_sha):
    need(not RECEIPT.exists(), "Pair readiness already recorded; use verify")
    if not CACHE.exists():
        with tempfile.TemporaryDirectory(prefix="dr100-support-study-stage-", dir=CACHE.parent) as temporary:
            directory = Path(temporary)
            staging = directory / "pairs"
            staging.mkdir()
            for candidate in plan["candidates"]:
                source, target = derive_pair(candidate, plan)
                folder = staging / Path(candidate["name"]).stem
                folder.mkdir()
                np.save(folder / "input.npy", source, allow_pickle=False)
                np.save(folder / "target.npy", target, allow_pickle=False)
                print("PREPARED_DR100_PAIR", candidate["name"], flush=True)
            staged = verify_cache(plan, staging)
            need(not CACHE.exists(), "Cache destination appeared while preparing pairs")
            staging.rename(CACHE)
            need(verify_cache(plan, CACHE) == staged, "Published cache differs from staging")
    rows = verify_cache(plan, CACHE)
    write_once(RECEIPT, {"schema": "dr100-support-study-pair-readiness-v1", "plan_sha256": plan_sha,
                         "candidate_pairs_verified": len(rows), "rows": rows, "working_wh": plan["geometry"]["candidate_working_wh"],
                         "input_identity_in_both_proposed_arms": True, "fixed_acquisition_targets": True,
                         "historical_pairs": "Existing 571-pair committed preflight bound; no historical pixel reads in this preparation.",
                         "training_admission": False, "models_accessed": False, "protected_access": False})
    print("DR100_SUPPORT_PAIR_READINESS", sha(RECEIPT), flush=True)


def verify_pairs(plan, plan_sha):
    receipt = read_committed(RECEIPT)
    need(receipt["plan_sha256"] == plan_sha and receipt["candidate_pairs_verified"] == len(NAMES)
         and receipt["training_admission"] is False and receipt["rows"] == verify_cache(plan, CACHE), "Pair readiness differs")
    print("DR100_SUPPORT_PAIRS_VERIFIED", len(NAMES), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "prepare-pairs", "verify-pairs"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    if args.command == "design":
        write_once(PLAN, build_plan())
        print("DR100_SUPPORT_STUDY_DESIGN", sha(PLAN), flush=True)
    else:
        need(bool(args.plan_sha), "Expected design SHA required")
        plan = load_plan(args.plan_sha)
        if args.command == "prepare-pairs":
            prepare_pairs(plan, args.plan_sha)
        else:
            verify_pairs(plan, args.plan_sha)
