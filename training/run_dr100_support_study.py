"""Execute the frozen budget-matched follow-up in its own run namespace.

The original study's optimizer, forward, resume and metrics are reused. The
prepare command binds execution code without reading models or updating them.
Full preflight and disposable smoke are separate from production commands.
"""

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

import dr100_support_study_data as Data
import prepare_dr100_support_study as S
import neutral_wb_study_data as D
import run_neutral_wb_study as T
from provia_color_pilot import dev_metrics


CODE = Path(__file__).resolve()
EXECUTION = S.DIAG / "dr100-support-study-execution.json"
CANDIDATE_PREFLIGHT = S.DIAG / "dr100-support-study-candidate-preflight.json"
PREFLIGHT = S.DIAG / "dr100-support-study-full-preflight.json"
SMOKE = S.DIAG / "dr100-support-study-smoke.json"
ROOT = S.ROOT / "training/checkpoints/dr100-support-study"
REPORT = S.ROOT / "training/runs/dr100-support-study-report.json"
ENDPOINT_FORMAT = "dr100-support-study-endpoint-v1"
METRICS = ("mean_dE00", "p95_dE00", "linear_l1_unclamped")


def execution_spec(design_sha, readiness_sha):
    plan = S.load_plan(design_sha)
    S.read_committed(S.RECEIPT, readiness_sha)
    proof = S.read_committed(CANDIDATE_PREFLIGHT)
    S.need(proof["passed"] and proof["design_sha256"] == design_sha and proof["pair_readiness_sha256"] == readiness_sha
           and proof["data_adapter_sha256"] == S.sha(Path(Data.__file__).resolve())
           and proof["identity_tensors_both_arms"] == proof["candidate_development_refusals"] == len(S.NAMES)
           and proof["schedules_reconstructed"] == len(S.SEEDS), "Candidate preparation proof differs")
    paths = [CODE, Path(Data.__file__).resolve(), S.PLAN, S.RECEIPT, CANDIDATE_PREFLIGHT]
    for filename in ("prepare_dr100_support_study.py", "cache_dr100_support_study_pairs.py", "neutral_wb_study_data.py",
                     "run_neutral_wb_study.py", "matched_gamma_data.py", "provia_color_pilot.py", "color_metrics.py", "model.py"):
        paths.append(S.ROOT / "training" / filename)
    return {"schema": "dr100-support-study-execution-v1", "design_sha256": design_sha,
            "pair_readiness_sha256": readiness_sha, "bindings": {S.relative(path): S.sha(path) for path in paths},
            "expected_training_environment": plan["expected_training_environment"],
            "run_root": S.relative(ROOT), "production_runs": len(S.SEEDS) * len(S.ARMS),
            "production_updates_per_run": S.EPOCHS * S.SLOTS,
            "scope": "Execution code binding only. Full pair preflight and disposable smoke must pass before production. No model promotion, protected access or app integration."}


def check_environment(execution):
    actual = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
              "mps_available": torch.backends.mps.is_available(), "platform": platform.platform()}
    S.need(actual == execution["expected_training_environment"], "Historical control environment differs")


def load_execution(expected):
    execution = S.read_committed(EXECUTION, expected)
    S.need(execution == execution_spec(execution["design_sha256"], execution["pair_readiness_sha256"]), "Execution binding differs")
    check_environment(execution)
    return execution, Data.PreparedStudy(execution["design_sha256"], execution["pair_readiness_sha256"])


def full_preflight(study, execution_sha):
    S.need(not PREFLIGHT.exists(), "Full-pair proof already exists")
    candidate_proof = Data.candidate_preflight(study)
    identity_pairs = 0
    for index, row in enumerate(study.parent["scenes"], 1):
        g = study.get(row["name"], "G", row["role"])
        n = study.get(row["name"], "neutral", row["role"])
        S.need(g[0].shape == n[0].shape and torch.equal(g[1], n[1]) and torch.equal(g[2], n[2]), "Historical paired contract differs")
        if row["neutral_kind"] == "G":
            S.need(torch.equal(g[0], n[0]), "Historical identity pair differs")
            identity_pairs += 1
        if index % 25 == 0:
            print("DR100_SUPPORT_HISTORICAL_PREFLIGHT", index, 571, flush=True)
    S.need(identity_pairs == 38 and len(study.parent["scenes"]) == 571, "Historical preflight coverage differs")
    S.write_once(PREFLIGHT, {"passed": True, "execution_sha256": execution_sha, "historical_pairs": 571,
                             "historical_identity_pairs": identity_pairs, "candidate_preflight": candidate_proof,
                             "total_unique_pairs": 580, "production_updates": 0})
    print("DR100_SUPPORT_FULL_PREFLIGHT_PASS", flush=True)


def preflight_proof(execution_sha):
    proof = S.read_committed(PREFLIGHT)
    S.need(proof["passed"] and proof["execution_sha256"] == execution_sha
           and proof["total_unique_pairs"] == 580 and proof["candidate_preflight"]["candidate_pairs"] == 9, "Full preflight proof differs")
    return proof


def smoke(study, execution_sha):
    S.need(not SMOKE.exists(), "Smoke proof already exists")
    preflight_proof(execution_sha)
    resume = T.fixture_exact_resume()
    S.need(resume["equal"] and resume["stale_refused"] and resume["unknown_refused"], "Resume fixture failed")
    canaries = study.plan["evaluation"]["canary_names"]
    names = [next(name for name in canaries if name in study.historical_names["fit"]),
             next(name for name in canaries if name in study.candidates)]
    device = D.device()
    S.need(device.type == "mps", "Frozen production device differs")
    losses = {}
    T.check_r11()
    for arm in S.ARMS:
        model = D.initialise(study.plan, S.SEEDS[0], device)
        T.seed_everything(S.SEEDS[0])
        optimizer = T.make_optimizer(model, study.plan["training"]["lr"])
        model.train()
        losses[arm] = []
        for name in names:
            x, y, condition = study.get(name, arm, "fit")
            losses[arm].append(T.update(model, optimizer, x, y, condition,
                                       lambda mdl, xx, cc: D.forward(mdl, study.plan, xx, cc, device)))
        del model, optimizer
    T.check_r11()
    S.write_once(SMOKE, {"passed": True, "execution_sha256": execution_sha, "full_preflight_sha256": S.sha(PREFLIGHT),
                         "resume": resume, "device": str(device), "scenes": names, "losses": losses,
                         "disposable_updates": 4, "production_updates": 0})
    print("DR100_SUPPORT_SMOKE_PASS", flush=True)


def production_proofs(execution_sha):
    preflight_proof(execution_sha)
    proof = S.read_committed(SMOKE)
    S.need(proof["passed"] and proof["execution_sha256"] == execution_sha and proof["full_preflight_sha256"] == S.sha(PREFLIGHT)
           and proof["resume"]["equal"] and proof["resume"]["stale_refused"] and proof["resume"]["unknown_refused"]
           and proof["disposable_updates"] == 4, "Smoke proof differs")


def run_folder(seed, arm):
    S.need(seed in S.SEEDS and arm in S.ARMS, "Unknown run identity")
    return ROOT / f"seed{seed}-{arm}"


def identity(study, execution_sha, seed, arm):
    S.need(seed in S.SEEDS and arm in S.ARMS, "Unknown run identity")
    training = study.plan["training"]
    return {"study": S.STUDY, "execution_sha256": execution_sha, "design_sha256": study.design_sha,
            "pair_readiness_sha256": study.readiness_sha, "seed": seed, "arm": arm,
            "initial_state_sha256": study.plan["initial_state_sha256"][str(seed)],
            "order_sha256": study.plan["schedules"][str(seed)]["order_sha256"], "model_config_sha256": S.digest(study.plan["model_config"]),
            "epochs": training["epochs"], "lr": training["lr"], "eta_min": training["eta_min"], "batch_size": training["batch_size"],
            "betas": list(T.BETAS), "eps": T.EPS, "weight_decay": T.WEIGHT_DECAY, "loss": "linear_l1_mean", "fit_count": S.SLOTS,
            "trainer_sha256": S.sha(CODE), "data_api_sha256": S.sha(Path(Data.__file__).resolve())}


def endpoint(study, execution_sha, seed, arm, recover_record=False):
    folder = run_folder(seed, arm)
    path, record = folder / "endpoint.pt", folder / "endpoint.json"
    digest = S.sha(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    wanted = identity(study, execution_sha, seed, arm)
    S.need(checkpoint["format"] == ENDPOINT_FORMAT and all(meta[key] == value for key, value in wanted.items())
           and meta["complete"] and meta["epoch"] == S.EPOCHS and meta["global_updates"] == S.EPOCHS * S.SLOTS
           and D.state_digest(checkpoint["model"]) == meta["state_sha256"], "Endpoint identity or digest differs")
    S.need(len(meta["history"]) == S.EPOCHS, "Endpoint history incomplete")
    for epoch, row in enumerate(meta["history"], 1):
        expected_lr = wanted["eta_min"] + (wanted["lr"] - wanted["eta_min"]) * (1 + math.cos(math.pi * (epoch - 1) / S.EPOCHS)) / 2
        S.need(row["epoch"] == epoch and row["updates"] == S.SLOTS and math.isfinite(row["mean_linear_l1"])
               and abs(row["lr"] - expected_lr) < 1e-12, "Endpoint budget or LR history differs")
    expected_record = {"endpoint": S.relative(path), "endpoint_sha256": digest,
                       "meta": {key: value for key, value in meta.items() if key != "history"}}
    if recover_record and not record.exists():
        S.write_once(record, expected_record)
    S.need(json.loads(record.read_text()) == expected_record and S.sha(path) == digest, "Endpoint record differs")
    return checkpoint, digest


def train(study, execution_sha, seed, arm):
    production_proofs(execution_sha)
    folder = run_folder(seed, arm)
    ep, rec = folder / "endpoint.pt", folder / "endpoint.json"
    if ep.exists() or rec.exists():
        endpoint(study, execution_sha, seed, arm, recover_record=True)
        print("DR100_SUPPORT_ENDPOINT_ALREADY_COMPLETE", seed, arm, flush=True)
        return
    T.check_r11()
    device = D.device()
    S.need(device.type == "mps", "Frozen production device differs")
    model = D.initialise(study.plan, seed, device)
    T.seed_everything(seed)
    training = study.plan["training"]
    optimizer = T.make_optimizer(model, training["lr"])
    scheduler = T.make_scheduler(optimizer, S.EPOCHS, training["eta_min"])
    wanted = identity(study, execution_sha, seed, arm)
    orders = study.orders(seed)

    def status(state, progress, total, **extra):
        T.atomic_json(folder / "status.json", {"study": S.STUDY, "seed": seed, "arm": arm, "state": state,
                                             "execution_sha256": execution_sha, "global_updates": progress["global_updates"],
                                             "epochs_completed": progress["epoch"], "total_updates": total,
                                             "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})

    result = T.run(model, optimizer, scheduler, orders, lambda name: study.get(name, arm, "fit"),
                   lambda mdl, x, c: D.forward(mdl, study.plan, x, c, device), folder / "state.pt", wanted,
                   status=status, tag=f"DR100 seed{seed} {arm}")
    progress = result["progress"]
    S.need(result["complete"] and progress["epoch"] == S.EPOCHS and progress["global_updates"] == S.EPOCHS * S.SLOTS,
           "Production endpoint incomplete")
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    meta = {**wanted, "epoch": S.EPOCHS, "complete": True, "global_updates": progress["global_updates"],
            "history": progress["history"], "state_sha256": D.state_digest(weights)}
    T.atomic_torch_save({"format": ENDPOINT_FORMAT, "model": weights, "meta": meta}, ep)
    _, digest = endpoint(study, execution_sha, seed, arm, recover_record=True)
    T.check_r11()
    status("complete", progress, S.EPOCHS * S.SLOTS, endpoint_sha256=digest)


def evaluation_path(seed, arm):
    run_folder(seed, arm)
    return S.ROOT / f"training/runs/dr100-support-study-seed{seed}-{arm}-eval.json"


def diagnostic_names(study):
    return sorted(set(study.candidates) | (set(study.plan["evaluation"]["canary_names"]) & study.historical_names["fit"]))


def validate_eval(study, execution_sha, seed, arm, result, endpoint_sha):
    S.need(result["schema"] == "dr100-support-study-endpoint-eval-v1" and result["execution_sha256"] == execution_sha
           and result["seed"] == seed and result["arm"] == arm and result["endpoint_sha256"] == endpoint_sha and result["device"] == "cpu"
           and set(result["development"]) == study.historical_names["development"]
           and set(result["fit_diagnostics"]) == set(diagnostic_names(study)), "Evaluation identity or scope differs")
    for scores in (result["development"], result["fit_diagnostics"]):
        for metrics in scores.values():
            S.need(all(type(metrics[key]) in (int, float) and math.isfinite(metrics[key]) for key in METRICS), "Nonfinite evaluation metric")


def evaluate(study, execution_sha, seed, arm):
    checkpoint, digest = endpoint(study, execution_sha, seed, arm)
    path = evaluation_path(seed, arm)
    device = torch.device("cpu")
    model = D.initialise(study.plan, seed, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    def score(name, role):
        x, y, condition = study.get(name, arm, role)
        pred = D.forward(model, study.plan, x, condition, device)
        S.need(bool(torch.isfinite(pred).all()), "Nonfinite prediction")
        return dev_metrics(pred, y)

    with torch.no_grad():
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = {"schema": "dr100-support-study-endpoint-eval-v1", "execution_sha256": execution_sha,
                      "seed": seed, "arm": arm, "endpoint_sha256": digest, "device": "cpu",
                      "development": {name: score(name, "development") for name in sorted(study.historical_names["development"])},
                      "fit_diagnostics": {name: score(name, "fit") for name in diagnostic_names(study)}}
            validate_eval(study, execution_sha, seed, arm, result, digest)
            S.write_once(path, result)
        validate_eval(study, execution_sha, seed, arm, result, digest)
        model = D.initialise(study.plan, seed, device)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        canary_checks = []
        for name in study.plan["evaluation"]["canary_names"]:
            group, role = ("development", "development") if name in study.historical_names["development"] else ("fit_diagnostics", "fit")
            independent = score(name, role)
            gaps = {}
            for metric, tolerance in study.plan["evaluation"]["canary_tolerances"].items():
                gaps[metric] = abs(independent[metric] - result[group][name][metric])
                S.need(gaps[metric] <= tolerance, "Canary numerical reproduction differs")
            canary_checks.append({"name": name, "metric_abs_gaps": gaps})
    return result, canary_checks


def mean(values):
    values = list(values)
    S.need(bool(values) and all(math.isfinite(value) for value in values), "Invalid score aggregate")
    return math.fsum(values) / len(values)


def summarize(parent, plan, old, new):
    """Pure prospective paired arithmetic; old and new metrics share the frozen dev roster."""
    rows = [row for row in parent["scenes"] if row["role"] == "development"]
    groups = {"all": [row["name"] for row in rows], "identity": [row["name"] for row in rows if row["neutral_kind"] == "G"],
              "treated": [row["name"] for row in rows if row["neutral_kind"] != "G"]}
    groups.update({f"DR{dr}": [row["name"] for row in rows if row["captureDynamicRange"] == dr] for dr in (100, 200, 400)})
    S.need({key: len(names) for key, names in groups.items()} == {"all": 116, "identity": 37, "treated": 79, "DR100": 12, "DR200": 25, "DR400": 79},
           "Development groups differ")
    per_seed, per_scene = {}, {}
    for seed in S.SEEDS:
        comparisons = {}
        per_scene[str(seed)] = {}
        for name in groups["all"]:
            per_scene[str(seed)][name] = {metric: {arm: {"historical": old[seed, arm][name][metric], "support": new[seed, arm][name][metric]}
                                                    for arm in S.ARMS} for metric in METRICS}
        for group, names in groups.items():
            scores = {}
            for metric in METRICS:
                hg, hn = (mean(old[seed, arm][name][metric] for name in names) for arm in S.ARMS)
                ng, nn = (mean(new[seed, arm][name][metric] for name in names) for arm in S.ARMS)
                scores[metric] = {"historical_G": hg, "historical_neutral": hn, "support_G": ng, "support_neutral": nn,
                                  "G_change": ng - hg, "neutral_change": nn - hn, "historical_neutral_minus_G": hn - hg,
                                  "support_neutral_minus_G": nn - ng, "change_in_neutral_minus_G": (nn - ng) - (hn - hg)}
            comparisons[group] = scores
        per_seed[str(seed)] = comparisons
    paired = lambda seed, group, metric: per_seed[str(seed)][group][metric]["support_neutral_minus_G"]
    dr100 = {str(seed): per_seed[str(seed)]["DR100"]["mean_dE00"] for seed in S.SEEDS}
    repeatable = all(value["neutral_change"] < 0 and value["change_in_neutral_minus_G"] < 0 for value in dr100.values())
    screen = plan["evaluation"]["screen"]
    all_means = [paired(seed, "all", "mean_dE00") for seed in S.SEEDS]
    checks = {"pooled_dev_mean": mean(all_means) <= screen["pooled_dev_mean_delta_max"],
              "every_seed_dev_mean": all(value < screen["each_seed_dev_mean_delta_strict_max"] for value in all_means),
              "pooled_dev_scene_p95": mean(paired(seed, "all", "p95_dE00") for seed in S.SEEDS) <= screen["pooled_dev_mean_scene_p95_delta_max"],
              "treated_pooled_mean": mean(paired(seed, "treated", "mean_dE00") for seed in S.SEEDS) < screen["treated79_pooled_mean_delta_strict_max"],
              "identity_each_seed": all(paired(seed, "identity", "mean_dE00") <= screen["identity37_each_seed_mean_delta_max"] for seed in S.SEEDS)}
    return {"primary_repeatable_dr100_neutral_retention_improvement": repeatable, "primary_dr100_per_seed": dr100,
            "new_paired_screen": {"checks": checks, "passed": all(checks.values())}, "historical_screen_passed": False,
            "per_seed_group_metrics": per_seed, "per_scene_development_metrics": per_scene}


def report(study, execution_sha):
    old, new, endpoints = {}, {}, {}
    for seed in S.SEEDS:
        for arm in S.ARMS:
            path = S.ROOT / f"training/runs/neutral-wb-study-seed{seed}-{arm}-eval.json"
            historical = S.read_committed(path)
            S.need(S.sha(path) == study.plan["bindings"][S.relative(path)], "Historical evaluation changed")
            old[seed, arm] = {name: historical["scenes"][name]["metrics"] for name in study.historical_names["development"]}
            evaluated, canary_checks = evaluate(study, execution_sha, seed, arm)
            new[seed, arm] = evaluated["development"]
            endpoints[f"{seed}/{arm}"] = {"endpoint_sha256": evaluated["endpoint_sha256"], "evaluation_sha256": S.sha(evaluation_path(seed, arm)),
                                             "fit_diagnostics": evaluated["fit_diagnostics"], "canary_checks": canary_checks}
    result = {"schema": "dr100-support-study-report-v1", "execution_sha256": execution_sha, "complete": True,
              "endpoint_fingerprints": endpoints, **summarize(study.parent, study.plan, old, new),
              "canary_scope": "Independent repeat of the frozen metadata-selected canaries through the same forward and metric implementation.",
              "scope": "Internal previously used development comparison only; no protected evaluation, model promotion or app integration."}
    if REPORT.exists():
        previous = json.loads(REPORT.read_text())
        for label, expected in result["endpoint_fingerprints"].items():
            recorded = previous["endpoint_fingerprints"][label]["canary_checks"]
            S.need([row["name"] for row in recorded] == [row["name"] for row in expected["canary_checks"]], "Recorded canary coverage differs")
            for row in recorded:
                S.need(all(0 <= row["metric_abs_gaps"][metric] <= limit for metric, limit in study.plan["evaluation"]["canary_tolerances"].items()),
                       "Recorded canary numerical check differs")
            expected["canary_checks"] = recorded
        S.need(previous == result, "Existing report differs")
    else:
        S.write_once(REPORT, result)
    print("DR100_SUPPORT_REPORT", S.sha(REPORT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "preflight", "smoke", "train", "all", "report"))
    parser.add_argument("--design-sha")
    parser.add_argument("--readiness-sha")
    parser.add_argument("--execution-sha")
    parser.add_argument("--seed", type=int, choices=S.SEEDS)
    parser.add_argument("--arm", choices=S.ARMS)
    args = parser.parse_args()
    if args.command == "prepare":
        S.need(bool(args.design_sha and args.readiness_sha), "Exact design and readiness SHA required")
        spec = execution_spec(args.design_sha, args.readiness_sha)
        check_environment(spec)
        S.write_once(EXECUTION, spec)
        print("DR100_SUPPORT_EXECUTION", S.sha(EXECUTION), flush=True)
    else:
        S.need(bool(args.execution_sha), "Expected execution SHA required")
        execution, study = load_execution(args.execution_sha)
        if args.command == "preflight":
            full_preflight(study, args.execution_sha)
        elif args.command == "smoke":
            with T.global_lock():
                smoke(study, args.execution_sha)
        elif args.command == "train":
            S.need(args.seed in S.SEEDS and args.arm in S.ARMS, "Exact seed and arm required")
            with T.global_lock():
                train(study, args.execution_sha, args.seed, args.arm)
        else:
            production_proofs(args.execution_sha)
            with T.global_lock():
                if args.command == "all":
                    for seed in S.SEEDS:
                        for arm in S.ARMS:
                            train(study, args.execution_sha, seed, arm)
                            evaluate(study, args.execution_sha, seed, arm)
                report(study, args.execution_sha)
