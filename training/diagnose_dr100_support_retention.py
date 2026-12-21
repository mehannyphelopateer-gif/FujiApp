"""Explain the completed support study and test source-policy routing on development only.

The routing intervention is post-hoc and separate from the frozen paired
training studies. It keeps all three paired seeds, applies the existing source
policy, and reproduces selected endpoint scores against the same targets.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

import neutral_wb_study_data as D
import prepare_dr100_support_study as S
import run_dr100_support_study as R
from provia_color_pilot import dev_metrics


CODE = Path(__file__).resolve()
COMPLETION = S.DIAG / "dr100-support-study-completion-verification.json"
ANALYSIS = S.DIAG / "dr100-support-retention-analysis.json"
PLAN = S.DIAG / "dr100-support-identity-routing-plan.json"
RESULT = S.ROOT / "training/runs/dr100-support-identity-routing-report.json"
VERIFY = S.DIAG / "dr100-support-identity-routing-verification.json"
METRICS = R.METRICS


def mean(values):
    values = list(values)
    S.need(values and all(type(value) in (int, float) and math.isfinite(value) for value in values), "Invalid metric group")
    return math.fsum(values) / len(values)


def groups(rows):
    result = {"all": [r["name"] for r in rows],
              "identity": [r["name"] for r in rows if r["neutral_kind"] == "G"],
              "treated": [r["name"] for r in rows if r["neutral_kind"] != "G"]}
    for dr in (100, 200, 400):
        result[f"DR{dr}"] = [r["name"] for r in rows if r["captureDynamicRange"] == dr]
    S.need({key: len(value) for key, value in result.items()} == {"all": 116, "identity": 37, "treated": 79, "DR100": 12, "DR200": 25, "DR400": 79},
           "Development group roster differs")
    return result


def chosen_arm(row):
    """Existing policy metadata only; no metric, scene-name, or seed selection."""
    S.need(row["role"] == "development" and row["neutral_kind"] in ("G", "W", "P"), "Source outside development policy")
    g, neutral = row["inputs"]["G"], row["inputs"]["neutral"]
    S.need(g["kind"] == "G" and neutral["kind"] == row["neutral_kind"]
           and g["source_raf_sha256"] == neutral["source_raf_sha256"]
           and g["wasm_sha256"] == neutral["wasm_sha256"], "Source input contract differs")
    if row["neutral_kind"] == "G":
        S.need(row["policy_subgroup"] == "identity" and g == neutral, "Identity input differs")
        return "G"
    S.need(row["policy_subgroup"] == "treated", "Treated input classification differs")
    return "neutral"


def context():
    execution = S.read_committed(R.EXECUTION)
    execution_sha = S.sha(R.EXECUTION)
    S.need(execution == R.execution_spec(execution["design_sha256"], execution["pair_readiness_sha256"]), "Execution binding differs")
    support_plan = S.read_committed(S.PLAN, execution["design_sha256"])
    proof = S.read_committed(COMPLETION)
    report = S.read_committed(R.REPORT, proof["report_sha256"])
    parent = S.read_committed(S.PARENT, S.PARENT_SHA)
    rows = [r for r in parent["scenes"] if r["role"] == "development"]
    names = set(groups(rows)["all"])
    S.need(proof["verified"] and proof["execution_sha256"] == execution_sha and proof["completed_runs"] == 6
           and proof["total_production_updates"] == 54600 and report["complete"]
           and report["execution_sha256"] == execution_sha and report["new_paired_screen"]["passed"] is False
           and report["primary_repeatable_dr100_neutral_retention_improvement"] is False, "Completed follow-up proof differs")
    old, new, paths = {}, {}, [R.EXECUTION, S.PLAN, S.PARENT, COMPLETION, R.REPORT]
    for seed in S.SEEDS:
        for arm in S.ARMS:
            label = f"{seed}/{arm}"
            old_path = S.ROOT / f"training/runs/neutral-wb-study-seed{seed}-{arm}-eval.json"
            old_eval = S.read_committed(old_path, support_plan["bindings"][S.relative(old_path)])
            new_path = R.evaluation_path(seed, arm)
            new_eval = S.read_committed(new_path, proof["endpoints"][label]["evaluation_sha256"])
            S.need(set(new_eval["development"]) == names and new_eval["execution_sha256"] == execution_sha
                   and new_eval["seed"] == seed and new_eval["arm"] == arm
                   and new_eval["endpoint_sha256"] == proof["endpoints"][label]["endpoint_sha256"]
                   == report["endpoint_fingerprints"][label]["endpoint_sha256"], "Evaluation provenance differs")
            old[seed, arm] = {name: old_eval["scenes"][name]["metrics"] for name in names}
            new[seed, arm] = new_eval["development"]
            paths.extend((old_path, new_path))
    S.need(all(report[key] == value for key, value in R.summarize(parent, support_plan, old, new).items()), "Completed report arithmetic differs")
    bindings = {S.relative(path): S.sha(path) for path in paths}
    return SimpleNamespace(execution=execution, execution_sha=execution_sha, support_plan=support_plan,
                           parent=parent, rows=rows, old=old, new=new, bindings=bindings, proof=proof)


def analyze(c):
    """Describe saved identity-scene results without opening media, models, or changing a gate."""
    by_group = groups(c.rows)
    identity_rows = [r for r in c.rows if r["neutral_kind"] == "G"]
    per_seed = {}
    for seed in S.SEEDS:
        series = []
        for row in identity_rows:
            name = row["name"]
            historical = {arm: c.old[seed, arm][name] for arm in S.ARMS}
            support = {arm: c.new[seed, arm][name] for arm in S.ARMS}
            comparisons = {}
            for metric in METRICS:
                hg, hn = historical["G"][metric], historical["neutral"][metric]
                g, n = support["G"][metric], support["neutral"][metric]
                comparisons[metric] = {"historical_G": hg, "historical_neutral": hn, "support_G": g, "support_neutral": n,
                                       "G_change": g - hg, "neutral_change": n - hn, "support_gap": n - g,
                                       "gap_change": (n - g) - (hn - hg)}
            series.append({"name": name, "capture_dr": row["captureDynamicRange"], "session": row["session"],
                           "source_wb_mode": row["source_wb_mode"], "source_kelvin": row["source_kelvin"],
                           "metrics": comparisons})
        per_dr = {}
        for dr in (100, 200):
            selected = [r["metrics"]["mean_dE00"] for r in series if r["capture_dr"] == dr]
            per_dr[str(dr)] = {"scenes": len(selected), "mean_gap": mean(r["support_gap"] for r in selected),
                               "contribution_to_identity_mean_gap": math.fsum(r["support_gap"] for r in selected) / len(identity_rows),
                               "scenes_with_positive_gap": sum(r["support_gap"] > 0 for r in selected),
                               "scenes_with_neutral_absolute_improvement": sum(r["neutral_change"] < 0 for r in selected),
                               "scenes_with_G_absolute_improvement": sum(r["G_change"] < 0 for r in selected),
                               "scenes_with_increased_gap": sum(r["gap_change"] > 0 for r in selected)}
        gaps = [r["metrics"]["mean_dE00"]["support_gap"] for r in series]
        ranked = sorted(series, key=lambda r: -r["metrics"]["mean_dE00"]["support_gap"])
        per_seed[str(seed)] = {"identity_mean_gap": mean(gaps), "identity_margin": c.support_plan["evaluation"]["screen"]["identity37_each_seed_mean_delta_max"],
                               "positive_gap_sum": math.fsum(max(gap, 0) for gap in gaps),
                               "negative_gap_sum": math.fsum(min(gap, 0) for gap in gaps), "by_DR": per_dr,
                               "ranked_identity_scenes": ranked}
    result = {"schema": "dr100-support-retention-analysis-v1", "scope": "Post-hoc description of the frozen historical and support evaluations. No source pixels, model weights, inference, or new training.",
              "bindings": {**c.bindings, S.relative(CODE): S.sha(CODE)}, "groups": {key: len(value) for key, value in by_group.items()},
              "identity_sessions": dict(Counter(r["session"] for r in identity_rows)), "per_seed": per_seed,
              "interpretation": "Identity inputs are identical in both arms. Differences reflect fitted predictor behavior. Seed 42 has both positive and negative scene gaps; seed 43's DR100 absolute errors decreased in both arms across the twelve scenes. The original primary and five-screen decisions stay frozen.",
              "correction_hypothesis": "Route identity G sources to the supported G predictor, and W/P treated sources to the same-seed supported neutral predictor. This retains the complete original development roster and both fitted predictors."}
    S.write_once(ANALYSIS, result)
    print("DR100_RETENTION_ANALYSIS", S.sha(ANALYSIS), flush=True)


def make_plan(c):
    analysis, digest = S.read_json(ANALYSIS)
    S.need(analysis["bindings"] == {**c.bindings, S.relative(CODE): S.sha(CODE)}, "Retention analysis differs")
    paths = [ANALYSIS, CODE, Path(D.__file__).resolve(), Path(R.__file__).resolve(), Path(S.__file__).resolve()]
    for filename in ("model.py", "matched_gamma_data.py", "provia_color_pilot.py", "color_metrics.py", "fjlrg_v2.py", "fjnrgb_profile.py"):
        paths.append(S.ROOT / "training" / filename)
    return {"schema": "dr100-support-identity-routing-plan-v1", "execution_sha256": c.execution_sha,
            "analysis_sha256": digest, "bindings": {**c.bindings, **{S.relative(path): S.sha(path) for path in paths}},
            "purpose": "Internal post-hoc evaluation of a two-predictor source-policy dispatch: G identity goes to the supported G predictor, W/P goes to the supported neutral predictor, pairing endpoints by seed. All original development rows are included. No weights, inputs, targets, conditions, or scene membership change.",
            "seeds": list(S.SEEDS), "device": "cpu", "cpu_threads": torch.get_num_threads(),
            "rows": [{"name": row["name"], "capture_dr": row["captureDynamicRange"], "neutral_kind": row["neutral_kind"],
                      "source_sha256": row["inputs"]["G"]["source_raf_sha256"], "routed_arm": chosen_arm(row)} for row in c.rows],
            "endpoints": {label: item["endpoint_sha256"] for label, item in c.proof["endpoints"].items()},
            "screen": c.support_plan["evaluation"]["screen"], "metric_tolerances": c.support_plan["evaluation"]["canary_tolerances"],
            "validation": "Compare the routed composite against the supported G endpoint on each of the 116 original development scenes. Recompute all five numerical criteria. Independently reproduce all 348 routed forward scores against the chosen endpoint's saved scores using the original CPU helper and fixed numeric tolerances. Report all three seeds.",
            "limits": "Development results were already inspected; this is an exploratory routing correction screen. The original paired-training and support primary decisions cannot change. Output remains internal; no protected access, app change, training, or best-seed selection.",
            "counts": {"development_scenes": 116, "G_routes": 37, "neutral_routes": 79, "forward_cells": 348}}


def screen(rows, baseline, routed, rules):
    """Apply the five prospective numerical criteria to the separate composite comparison."""
    by_group = groups(rows)
    values = {}
    for seed in S.SEEDS:
        values[str(seed)] = {group: {metric: mean(routed[seed][name][metric] for name in names) - mean(baseline[seed][name][metric] for name in names)
                                     for metric in METRICS} for group, names in by_group.items()}
    all_means = [values[str(seed)]["all"]["mean_dE00"] for seed in S.SEEDS]
    pooled_mean = mean(all_means)
    pooled_p95 = mean(values[str(seed)]["all"]["p95_dE00"] for seed in S.SEEDS)
    treated_mean = mean(values[str(seed)]["treated"]["mean_dE00"] for seed in S.SEEDS)
    identity_means = {str(seed): values[str(seed)]["identity"]["mean_dE00"] for seed in S.SEEDS}
    checks = {"pooled_dev_mean": pooled_mean <= rules["pooled_dev_mean_delta_max"],
              "every_seed_dev_mean": all(value < rules["each_seed_dev_mean_delta_strict_max"] for value in all_means),
              "pooled_dev_scene_p95": pooled_p95 <= rules["pooled_dev_mean_scene_p95_delta_max"],
              "treated_pooled_mean": treated_mean < rules["treated79_pooled_mean_delta_strict_max"],
              "identity_each_seed": all(value <= rules["identity37_each_seed_mean_delta_max"] for value in identity_means.values())}
    return {"checks": checks, "passed": all(checks.values()), "pooled_dev_mean": pooled_mean,
            "pooled_dev_scene_p95": pooled_p95, "treated_pooled_mean": treated_mean,
            "identity_per_seed": identity_means, "per_seed_group_delta": values}


def load_plan(c, expected):
    plan = S.read_committed(PLAN, expected)
    S.read_committed(ANALYSIS, plan["analysis_sha256"])
    S.need(plan == make_plan(c) and plan["counts"] == {"development_scenes": 116, "G_routes": 37, "neutral_routes": 79, "forward_cells": 348},
           "Frozen routing plan changed")
    return plan


def run(c, plan, plan_sha):
    S.need(not RESULT.exists(), "Routing report already exists")
    torch.set_num_threads(plan["cpu_threads"])
    # The old development data entrypoint revalidates every existing study binding.
    parent = D.load_manifest(S.PARENT_SHA)
    S.need(parent["scenes"] == c.parent["scenes"], "Historical development metadata differs")
    loaders = {arm: D.Pairs(parent, arm, role="development") for arm in S.ARMS}
    scope = SimpleNamespace(plan=c.support_plan, design_sha=c.execution["design_sha256"], readiness_sha=c.execution["pair_readiness_sha256"])
    selected = {seed: {} for seed in S.SEEDS}
    checks = []
    device = torch.device("cpu")
    for seed in S.SEEDS:
        for arm in S.ARMS:
            checkpoint, endpoint_sha = R.endpoint(scope, c.execution_sha, seed, arm)
            S.need(endpoint_sha == plan["endpoints"][f"{seed}/{arm}"], "Routing endpoint changed")
            model = D.initialise(c.support_plan, seed, device)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            names = [row["name"] for row in plan["rows"] if row["routed_arm"] == arm]
            with torch.no_grad():
                for index, name in enumerate(names, 1):
                    x, y, condition = loaders[arm].get(name)
                    prediction = D.forward(model, c.support_plan, x, condition, device)
                    S.need(bool(torch.isfinite(prediction).all()), "Nonfinite routed prediction")
                    metrics = dev_metrics(prediction, y)
                    expected = c.new[seed, arm][name]
                    gaps = {metric: abs(metrics[metric] - expected[metric]) for metric in METRICS}
                    for metric, gap in gaps.items():
                        S.need(math.isfinite(gap) and gap <= plan["metric_tolerances"][metric], f"Routed score reproduction failed: {seed}/{arm}/{name}/{metric}: {gap}")
                    selected[seed][name] = {metric: metrics[metric] for metric in METRICS}
                    checks.append({"seed": seed, "name": name, "arm": arm, "metric_abs_gaps": gaps})
                    if index % 25 == 0 or index == len(names):
                        print("ROUTING_REPRODUCED", seed, arm, index, len(names), flush=True)
            del checkpoint, model
    baseline = {seed: c.new[seed, "G"] for seed in S.SEEDS}
    frozen_routed = {seed: {row["name"]: c.new[seed, row["routed_arm"]][row["name"]] for row in plan["rows"]} for seed in S.SEEDS}
    S.need(len(checks) == plan["counts"]["forward_cells"] and all(len(value) == 116 for value in selected.values()), "Routed validation coverage incomplete")
    actual_screen = screen(c.rows, baseline, selected, plan["screen"])
    frozen_screen = screen(c.rows, baseline, frozen_routed, plan["screen"])
    S.need(actual_screen["checks"] == frozen_screen["checks"], "Actual and saved routing decisions differ")
    per_seed_dr100 = {}
    for seed in S.SEEDS:
        names = groups(c.rows)["DR100"]
        routed = mean(selected[seed][name]["mean_dE00"] for name in names)
        old_neutral = mean(c.old[seed, "neutral"][name]["mean_dE00"] for name in names)
        new_neutral = mean(c.new[seed, "neutral"][name]["mean_dE00"] for name in names)
        per_seed_dr100[str(seed)] = {"historical_neutral": old_neutral, "supported_neutral": new_neutral, "routed": routed,
                                    "routed_change_from_historical_neutral": routed - old_neutral, "routed_change_from_supported_neutral": routed - new_neutral}
    result = {"schema": "dr100-support-identity-routing-result-v1", "plan_sha256": plan_sha, "completed": True,
              "counts": plan["counts"], "endpoint_fingerprints": plan["endpoints"], "actual_screen": actual_screen,
              "saved_scores_screen": frozen_screen, "per_seed_dr100": per_seed_dr100,
              "routed_scores": {str(seed): value for seed, value in selected.items()}, "reproduction_checks": checks,
              "original_paired_screen_passed": False, "support_paired_screen_passed": False,
              "support_primary_retention_passed": False, "limits": plan["limits"]}
    S.write_once(RESULT, result)
    print("DR100_ROUTING_REPORT", S.sha(RESULT), "screen", actual_screen["passed"], flush=True)


def verify(c, plan, plan_sha):
    result, digest = S.read_json(RESULT)
    S.need(result["completed"] and result["plan_sha256"] == plan_sha and result["counts"] == plan["counts"]
           and result["endpoint_fingerprints"] == plan["endpoints"], "Routing result identity differs")
    assigned = {row["name"]: row["routed_arm"] for row in plan["rows"]}
    checks = {(row["seed"], row["name"]): row for row in result["reproduction_checks"]}
    S.need(len(checks) == len(result["reproduction_checks"]) == 348, "Duplicate or missing reproduction cells")
    baseline = {seed: c.new[seed, "G"] for seed in S.SEEDS}
    routed = {seed: result["routed_scores"][str(seed)] for seed in S.SEEDS}
    frozen = {seed: {name: c.new[seed, arm][name] for name, arm in assigned.items()} for seed in S.SEEDS}
    max_gaps = {key: 0.0 for key in METRICS}
    for seed in S.SEEDS:
        S.need(set(routed[seed]) == set(assigned), "Routed score roster differs")
        for name, arm in assigned.items():
            row = checks[seed, name]
            S.need(row["arm"] == arm, "Routed arm differs")
            for metric in METRICS:
                gap = abs(routed[seed][name][metric] - frozen[seed][name][metric])
                S.need(gap == row["metric_abs_gaps"][metric] and math.isfinite(gap) and gap <= plan["metric_tolerances"][metric], "Routed reproduction differs")
                max_gaps[metric] = max(max_gaps[metric], gap)
    S.need(screen(c.rows, baseline, routed, plan["screen"]) == result["actual_screen"]
           and screen(c.rows, baseline, frozen, plan["screen"]) == result["saved_scores_screen"], "Routing screen does not reproduce")
    # Independent paired-difference arithmetic, in addition to the differences of means above.
    roster = groups(c.rows)
    per_seed = {}
    for seed in S.SEEDS:
        per_seed[str(seed)] = {group: {metric: mean(routed[seed][name][metric] - baseline[seed][name][metric] for name in names)
                                       for metric in METRICS} for group, names in roster.items()}
        recorded = result["actual_screen"]["per_seed_group_delta"][str(seed)]
        S.need(all(abs(per_seed[str(seed)][group][metric] - recorded[group][metric]) <= 1e-10
                   for group in roster for metric in METRICS), "Independent arithmetic disagrees")
    rules = plan["screen"]
    checks_independent = {
        "pooled_dev_mean": mean(p["all"]["mean_dE00"] for p in per_seed.values()) <= rules["pooled_dev_mean_delta_max"],
        "every_seed_dev_mean": all(p["all"]["mean_dE00"] < rules["each_seed_dev_mean_delta_strict_max"] for p in per_seed.values()),
        "pooled_dev_scene_p95": mean(p["all"]["p95_dE00"] for p in per_seed.values()) <= rules["pooled_dev_mean_scene_p95_delta_max"],
        "treated_pooled_mean": mean(p["treated"]["mean_dE00"] for p in per_seed.values()) < rules["treated79_pooled_mean_delta_strict_max"],
        "identity_each_seed": all(p["identity"]["mean_dE00"] <= rules["identity37_each_seed_mean_delta_max"] for p in per_seed.values()),
    }
    S.need(checks_independent == result["actual_screen"]["checks"] and S.sha(RESULT) == digest, "Independent route gate differs")
    S.write_once(VERIFY, {"schema": "dr100-support-identity-routing-verification-v1", "verified": True,
                         "plan_sha256": plan_sha, "report_sha256": digest, "script_sha256": S.sha(CODE),
                         "reproduced_forward_cells": len(checks), "max_metric_abs_gaps": max_gaps,
                         "independent_gate_checks": checks_independent, "internal_screen_passed": all(checks_independent.values()),
                         "original_paired_screen_passed": False, "support_paired_screen_passed": False,
                         "scope": "Internal routed system on the previously examined development roster; prospective independent acceptance remains separate."})
    print("DR100_ROUTING_VERIFIED", S.sha(VERIFY), "screen", all(checks_independent.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("analyze", "prepare", "run", "verify"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    c = context()
    if args.command == "analyze":
        analyze(c)
    elif args.command == "prepare":
        S.write_once(PLAN, make_plan(c))
        print("DR100_ROUTING_PLAN", S.sha(PLAN), flush=True)
    else:
        S.need(bool(args.plan_sha), "Expected routing plan SHA required")
        plan = load_plan(c, args.plan_sha)
        run(c, plan, args.plan_sha) if args.command == "run" else verify(c, plan, args.plan_sha)
