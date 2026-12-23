"""Supplemental Claude-requested primary calculation and dependency checks."""

import argparse
from pathlib import Path
import subprocess

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import run_finalheldout_routing_validation as E
import run_finalheldout_routing_completion as C


TRIAL = P.DIAG / "final-heldout-completion-primary-equivalence.json"
FINAL = P.DIAG / "final-heldout-completion-dependency-verification.json"
CODE = Path(__file__).resolve()


def dependencies():
    original = S.read_committed(E.PLAN)
    S.need(E.design() == original, "Original scorer dependency changed")
    original_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", S.relative(E.PLAN)], cwd=P.ROOT, text=True).strip()
    changed = subprocess.check_output(["git", "log", "--format=%H", f"{original_commit}..HEAD", "--", *original["bindings"].keys()], cwd=P.ROOT, text=True).strip()
    S.need(not changed, "Bound scorer dependency changed in Git after original plan")
    return {"original_score_plan_sha256": S.sha(E.PLAN), "bound_dependencies_verified": len(original["bindings"]), "original_plan_commit": original_commit, "bound_dependency_commits_since_plan": 0}


def check():
    d = dependencies()
    plan = S.read_committed(C.PLAN)
    pre = S.read_committed(C.PREFLIGHT)
    S.need(pre["verified"] and pre["plan_sha256"] == S.sha(C.PLAN), "Original canary proof differs")
    original, manifest, inputs, refs, geometry, row_geometry, previous = C.context()
    models, support = E.load_models(original)
    max_gaps = {k: 0.0 for k in C.KEYS}
    count = 0
    for row in manifest["rows"]:
        case = row["case_id"]
        if case not in plan["original_canary_case_ids"]:
            continue
        S.need(row_geometry[case]["group"] == "5178x7752", "Expected original geometry canary")
        actual = C.alternate_score_case(row, manifest, inputs[case], refs[case], models, support, original, geometry["groups"]["5178x7752"])
        saved = C.old_case(case, previous, plan["original_score_plan_sha256"])
        pairs = [(actual["as_shot_identity"], saved["as_shot_identity"])]
        pairs.extend((actual[arm][str(seed)], saved[arm][str(seed)]) for arm in ("G", "routed") for seed in S.SEEDS)
        for a, b in pairs:
            for key in C.KEYS:
                gap = abs(a[key] - b[key])
                S.need(gap <= plan["metric_tolerances"][key], "Alternate primary path differs from immutable original")
                max_gaps[key] = max(max_gaps[key], gap)
        count += 1
    S.need(count == 2, "Direct alternate path trial coverage differs")
    S.write_once(TRIAL, {"schema": "final-heldout-completion-primary-equivalence-v1", "verified": True, "completion_plan_sha256": S.sha(C.PLAN), "code_sha256": S.sha(CODE), "dependencies": d, "original_geometry_canaries": count, "primary_endpoint_cases_compared": 12, "identity_cases_compared": 2, "max_primary_metric_abs_gaps": max_gaps, "scope": "Actual alternate implementation's primary scores on the two previously fixed original-geometry canaries compared against immutable original receipts. Supplementary implementation test only; no criterion, saved score or endpoint changes."})
    print("ALTERNATE_PRIMARY_EQUIVALENCE_PASS", S.sha(TRIAL), flush=True)


def finalize():
    d = dependencies()
    trial = S.read_committed(TRIAL)
    verification = S.read_committed(C.VERIFY)
    S.need(trial["verified"] and trial["dependencies"] == d and trial["code_sha256"] == S.sha(CODE) and trial["completion_plan_sha256"] == verification["completion_plan_sha256"] == S.sha(C.PLAN) and verification["verified"], "Final dependency or alternate path evidence differs")
    S.write_once(FINAL, {"schema": "final-heldout-completion-dependency-verification-v1", "verified": True, "completion_plan_sha256": S.sha(C.PLAN), "completion_verification_sha256": S.sha(C.VERIFY), "primary_equivalence_sha256": S.sha(TRIAL), "dependencies": d, "scope": "All original score dependencies verified before acceptance and again after the completion verifier. No bound dependency commit changed since the original score plan."})
    print("FINAL_DEPENDENCY_VERIFICATION_PASS", S.sha(FINAL), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "finalize"))
    args = parser.parse_args()
    (check if args.command == "check" else finalize)()
