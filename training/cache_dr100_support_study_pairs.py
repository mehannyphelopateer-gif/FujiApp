"""Prepare and verify the frozen study pairs on an AppleDouble filesystem.

The study design and its original preparation code remain frozen. This host
adapter recognizes only verified AppleDouble companions of expected entries.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

import prepare_dr100_support_study as S


CODE = Path(__file__).resolve()


def expected_entries(directory, names):
    S.need(directory.is_dir() and directory.resolve(strict=True) == directory, "Missing or aliased cache directory")
    entries = {path.name for path in directory.iterdir()}
    S.need(names <= entries, "Missing expected cache entry")
    for name in entries - names:
        path = directory / name
        S.need(name.startswith("._") and name[2:] in names
               and path.is_file() and path.resolve(strict=True) == path, "Unexpected cache entry")
        with path.open("rb") as stream:
            S.need(stream.read(8) == bytes.fromhex("0005160700020000"), "Unexpected companion file format")


def verify_cache(plan, directory):
    expected_entries(directory, {Path(name).stem for name in S.NAMES})
    width, height = plan["geometry"]["candidate_working_wh"]
    rows = []
    for candidate in plan["candidates"]:
        folder = directory / Path(candidate["name"]).stem
        expected_entries(folder, {"input.npy", "target.npy"})
        row = {"name": candidate["name"], "source_sha256": candidate["source_sha256"]}
        for filename, key in (("input.npy", "aligned_input_working_sha256"), ("target.npy", "target_working_sha256")):
            path = folder / filename
            before = S.sha(path)
            array = np.load(path, allow_pickle=False)
            S.need(array.dtype == np.float32 and array.shape == (height, width, 3) and np.isfinite(array).all()
                   and S.fingerprint(array) == candidate[key] and S.sha(path) == before,
                   f"Pair fingerprint differs: {path.name}")
            row[filename.removesuffix(".npy")] = {"file": S.relative(S.CACHE / folder.name / filename),
                                                  "sha256": before, "working_sha256": candidate[key]}
        rows.append(row)
    return rows


def prepare(plan, plan_sha):
    S.need(not S.RECEIPT.exists(), "Pair readiness already recorded; use verify")
    if not S.CACHE.exists():
        with tempfile.TemporaryDirectory(prefix="dr100-support-study-stage-", dir=S.CACHE.parent) as temporary:
            staging = Path(temporary) / "pairs"
            staging.mkdir()
            for candidate in plan["candidates"]:
                source, target = S.derive_pair(candidate, plan)
                folder = staging / Path(candidate["name"]).stem
                folder.mkdir()
                np.save(folder / "input.npy", source, allow_pickle=False)
                np.save(folder / "target.npy", target, allow_pickle=False)
                print("PREPARED_DR100_PAIR", candidate["name"], flush=True)
            staged = verify_cache(plan, staging)
            S.need(not S.CACHE.exists(), "Cache destination appeared while preparing pairs")
            staging.rename(S.CACHE)
            S.need(verify_cache(plan, S.CACHE) == staged, "Published cache differs from staging")
    rows = verify_cache(plan, S.CACHE)
    S.write_once(S.RECEIPT, {"schema": "dr100-support-study-pair-readiness-v1", "plan_sha256": plan_sha,
                           "cache_preparation_script_sha256": S.sha(CODE),
                           "candidate_pairs_verified": len(rows), "rows": rows,
                           "working_wh": plan["geometry"]["candidate_working_wh"],
                           "input_identity_in_both_proposed_arms": True, "fixed_acquisition_targets": True,
                           "host_adaptation": "AppleDouble companions of expected entries accepted only after checking file signature; all payload hashes verified unchanged.",
                           "historical_pairs": "Existing 571-pair committed preflight bound; no historical pixel reads in this preparation.",
                           "training_admission": False, "models_accessed": False, "protected_access": False})
    print("DR100_SUPPORT_PAIR_READINESS", S.sha(S.RECEIPT), flush=True)


def verify(plan, plan_sha):
    receipt = S.read_committed(S.RECEIPT)
    S.need(receipt["plan_sha256"] == plan_sha and receipt["cache_preparation_script_sha256"] == S.sha(CODE)
           and receipt["candidate_pairs_verified"] == len(S.NAMES) and receipt["training_admission"] is False
           and receipt["rows"] == verify_cache(plan, S.CACHE), "Pair readiness differs")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    parser.add_argument("--plan-sha", required=True)
    args = parser.parse_args()
    plan = S.load_plan(args.plan_sha)
    if args.command == "prepare":
        prepare(plan, args.plan_sha)
    else:
        verify(plan, args.plan_sha)
        print("DR100_SUPPORT_PAIRS_VERIFIED", len(S.NAMES), flush=True)
