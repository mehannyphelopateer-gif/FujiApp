"""Verify all six completed DR100 follow-up runs and publish their metadata.

This reads the frozen internal development evaluation records and the six new
fixed endpoints. It never evaluates a protected tier or promotes a checkpoint.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import prepare_dr100_support_study as S
import run_dr100_support_study as R


RECEIPT = S.DIAG / "dr100-support-study-completion-verification.json"
CODE = Path(__file__).resolve()


def mean(values):
    values = list(values)
    S.need(bool(values) and all(type(value) in (int, float) and math.isfinite(value) for value in values), "Nonfinite or absent metric")
    return math.fsum(values) / len(values)


def verify_arithmetic(parent, plan, historical, followup, report):
    """Independently reduce the frozen per-scene scores into the decision gates."""
    dev = [row for row in parent["scenes"] if row["role"] == "development"]
    all_names = [row["name"] for row in dev]
    identity = [row["name"] for row in dev if row["neutral_kind"] == "G"]
    treated = [row["name"] for row in dev if row["neutral_kind"] != "G"]
    dr100 = [row["name"] for row in dev if row["captureDynamicRange"] == 100]
    S.need((len(all_names), len(identity), len(treated), len(dr100)) == (116, 37, 79, 12), "Frozen development groups differ")

    def paired(rows, seed, names, metric):
        return mean(rows[seed, "neutral"][name][metric] - rows[seed, "G"][name][metric] for name in names)

    values = {}
    for seed in S.SEEDS:
        result = report["primary_dr100_per_seed"][str(seed)]
        neutral_change = mean(followup[seed, "neutral"][name]["mean_dE00"] - historical[seed, "neutral"][name]["mean_dE00"] for name in dr100)
        gap_change = paired(followup, seed, dr100, "mean_dE00") - paired(historical, seed, dr100, "mean_dE00")
        g_change = mean(followup[seed, "G"][name]["mean_dE00"] - historical[seed, "G"][name]["mean_dE00"] for name in dr100)
        for key, actual in (("neutral_change", neutral_change), ("change_in_neutral_minus_G", gap_change), ("G_change", g_change)):
            S.need(abs(result[key] - actual) <= 1e-10, f"Independent DR100 arithmetic differs: {seed}/{key}")
        values[str(seed)] = {"dr100_neutral_change": neutral_change, "dr100_G_change": g_change, "dr100_paired_gap_change": gap_change,
                             "dev_paired_mean": paired(followup, seed, all_names, "mean_dE00"),
                             "dev_paired_p95": paired(followup, seed, all_names, "p95_dE00"),
                             "treated_paired_mean": paired(followup, seed, treated, "mean_dE00"),
                             "identity_paired_mean": paired(followup, seed, identity, "mean_dE00")}
    primary = all(row["dr100_neutral_change"] < 0 and row["dr100_paired_gap_change"] < 0 for row in values.values())
    screen = plan["evaluation"]["screen"]
    gates = {
        "pooled_dev_mean": mean(row["dev_paired_mean"] for row in values.values()) <= screen["pooled_dev_mean_delta_max"],
        "every_seed_dev_mean": all(row["dev_paired_mean"] < screen["each_seed_dev_mean_delta_strict_max"] for row in values.values()),
        "pooled_dev_scene_p95": mean(row["dev_paired_p95"] for row in values.values()) <= screen["pooled_dev_mean_scene_p95_delta_max"],
        "treated_pooled_mean": mean(row["treated_paired_mean"] for row in values.values()) < screen["treated79_pooled_mean_delta_strict_max"],
        "identity_each_seed": all(row["identity_paired_mean"] <= screen["identity37_each_seed_mean_delta_max"] for row in values.values()),
    }
    S.need(report["primary_repeatable_dr100_neutral_retention_improvement"] is primary
           and report["new_paired_screen"] == {"checks": gates, "passed": all(gates.values())}
           and report["historical_screen_passed"] is False, "Independent decision differs from report")
    return {"per_seed": values, "primary_repeatable_dr100_neutral_retention_improvement": primary,
            "new_paired_screen": {"checks": gates, "passed": all(gates.values())}, "historical_screen_passed": False}


def verify(execution_sha):
    execution = S.read_committed(R.EXECUTION, execution_sha)
    S.need(execution == R.execution_spec(execution["design_sha256"], execution["pair_readiness_sha256"]), "Execution binding changed")
    R.production_proofs(execution_sha)
    plan = S.read_committed(S.PLAN, execution["design_sha256"])
    parent = S.read_committed(S.PARENT, S.PARENT_SHA)
    scope = SimpleNamespace(plan=plan, design_sha=execution["design_sha256"], readiness_sha=execution["pair_readiness_sha256"])
    report, report_sha = S.read_json(R.REPORT)
    S.need(report["schema"] == "dr100-support-study-report-v1" and report["execution_sha256"] == execution_sha and report["complete"],
           "Wrong or incomplete final report")
    dev_names = {row["name"] for row in parent["scenes"] if row["role"] == "development"}
    fit_names = {row["name"] for row in parent["scenes"] if row["role"] == "fit"}
    candidates = {row["name"] for row in plan["candidates"]}
    canaries = plan["evaluation"]["canary_names"]
    fit_diagnostics = candidates | (fit_names & set(canaries))
    labels = {f"{seed}/{arm}" for seed in S.SEEDS for arm in S.ARMS}
    S.need(set(report["endpoint_fingerprints"]) == labels and not (candidates & dev_names), "Endpoint or development roster differs")
    historical, followup, endpoints = {}, {}, {}
    for seed in S.SEEDS:
        for arm in S.ARMS:
            label = f"{seed}/{arm}"
            checkpoint, digest = R.endpoint(scope, execution_sha, seed, arm)
            status, _ = S.read_json(R.run_folder(seed, arm) / "status.json")
            S.need(status["state"] == "complete" and status["execution_sha256"] == execution_sha
                   and status["seed"] == seed and status["arm"] == arm and status["global_updates"] == S.EPOCHS * S.SLOTS
                   and status["endpoint_sha256"] == digest, f"Run status is not complete: {label}")
            evaluation, evaluation_sha = S.read_json(R.evaluation_path(seed, arm))
            recorded = report["endpoint_fingerprints"][label]
            S.need(evaluation["schema"] == "dr100-support-study-endpoint-eval-v1" and evaluation["execution_sha256"] == execution_sha
                   and evaluation["seed"] == seed and evaluation["arm"] == arm and evaluation["device"] == "cpu"
                   and evaluation["endpoint_sha256"] == digest == recorded["endpoint_sha256"]
                   and evaluation_sha == recorded["evaluation_sha256"] and set(evaluation["development"]) == dev_names
                   and set(evaluation["fit_diagnostics"]) == fit_diagnostics and evaluation["fit_diagnostics"] == recorded["fit_diagnostics"],
                   f"Evaluation integrity differs: {label}")
            checks = recorded["canary_checks"]
            S.need([row["name"] for row in checks] == canaries, f"Canary scope differs: {label}")
            for row in checks:
                S.need(set(row["metric_abs_gaps"]) == set(plan["evaluation"]["canary_tolerances"])
                       and all(0 <= row["metric_abs_gaps"][metric] <= limit for metric, limit in plan["evaluation"]["canary_tolerances"].items()),
                       f"Endpoint canary failed: {label}/{row['name']}")
            oldpath = S.ROOT / f"training/runs/neutral-wb-study-seed{seed}-{arm}-eval.json"
            old = S.read_committed(oldpath, plan["bindings"][S.relative(oldpath)])
            historical[seed, arm] = {name: old["scenes"][name]["metrics"] for name in dev_names}
            followup[seed, arm] = evaluation["development"]
            endpoints[label] = {"endpoint_sha256": digest, "state_sha256": checkpoint["meta"]["state_sha256"],
                                "evaluation_sha256": evaluation_sha, "completed_updates": checkpoint["meta"]["global_updates"],
                                "canaries_verified": len(checks)}
            print("VERIFIED_DR100_ENDPOINT", label, checkpoint["meta"]["global_updates"], flush=True)
            del checkpoint
    recomputed = R.summarize(parent, plan, historical, followup)
    S.need(all(report[key] == value for key, value in recomputed.items()), "Final report did not reproduce from the six evaluations")
    independent = verify_arithmetic(parent, plan, historical, followup, report)
    S.need(S.sha(R.REPORT) == report_sha, "Report changed during verification")
    result = {"schema": "dr100-support-study-completion-verification-v1", "verified": True,
              "execution_sha256": execution_sha, "report_sha256": report_sha,
              "verifier_sha256": S.sha(CODE), "endpoints": endpoints,
              "completed_runs": len(endpoints), "total_production_updates": sum(row["completed_updates"] for row in endpoints.values()),
              "independent_decision": independent,
              "scope": "Completeness, endpoint integrity, recorded numerical canaries and independently reduced internal development metrics. No protected evaluation or model promotion."}
    if RECEIPT.exists():
        S.need(S.read_json(RECEIPT)[0] == result, "Existing verification receipt differs")
    else:
        S.write_once(RECEIPT, result)
    print("DR100_SUPPORT_COMPLETION_VERIFIED", S.sha(RECEIPT), flush=True)
    return result


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=S.ROOT, check=check)


def publish():
    """Commit only the verified study results required for cross-device handoff."""
    paths = [S.relative(RECEIPT), S.relative(R.REPORT)]
    paths.extend(S.relative(R.evaluation_path(seed, arm)) for seed in S.SEEDS for arm in S.ARMS)
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=S.ROOT, text=True).strip()
    S.need(branch == "master", "Result publication requires the project master checkout")
    git("fetch", "origin")
    S.need(git("merge-base", "--is-ancestor", "origin/master", "HEAD", check=False).returncode == 0,
           "Remote has newer work; reconcile before publishing")
    git("add", "--", *paths)
    git("diff", "--cached", "--check", "--", *paths)
    if git("diff", "--cached", "--quiet", "--", *paths, check=False).returncode != 0:
        git("commit", "--only", "-m", "Record six completed DR100 support runs and verified paired evaluation", "--", *paths)
    git("push", "origin", "master")
    print("DR100_SUPPORT_RESULTS_PUBLISHED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-sha", required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    verify(args.execution_sha)
    if args.publish:
        publish()
