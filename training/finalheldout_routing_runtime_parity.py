"""Isolated runtime parity for the three frozen treated-route endpoints."""

import argparse
import copy
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import onnx
import onnxruntime as ort
import torch

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_routing_inputs as A
import run_dr100_support_study as R
import neutral_wb_study_data as D
import run_finalheldout_routing_validation as E
import dr100_independent_runtime_parity as I
from export_round11_onnx import InferenceWrapper, replace_export_group_norms


PLAN = P.DIAG / "final-heldout-runtime-parity-plan.json"
CANARIES = P.DIAG / "final-heldout-runtime-parity-canaries.json"
REPORT = P.DIAG / "final-heldout-runtime-parity-verification.json"
INPUT_CANARIES = P.DIAG / "final-heldout-routing-input-canaries.json"
LOCAL_CANARIES = P.OUTPUT / "final-heldout-routing-input-canaries.json"
OUT = P.OUTPUT / "final-heldout-runtime-parity"
BATCH_SIZE = 12


def design():
    inputs = S.read_committed(INPUT_CANARIES)
    plan = S.read_committed(A.PLAN)
    S.need(inputs["verified"] and inputs["source_count"] == 2 and inputs["plan_sha256"] == S.sha(A.PLAN), "Input canaries not qualified")
    previous = S.read_committed(I.REPORT)
    S.need(previous["verified"], "G runtime parity not verified")
    paths = [Path(__file__).resolve(), A.PLAN, INPUT_CANARIES, I.PLAN, I.REPORT, P.ROUTE_PLAN, R.EXECUTION, P.ROOT / "training/run_finalheldout_routing_validation.py", I.WEB, I.ORT.parent / "package.json"]
    paths.extend(P.ROOT / "training" / name for name in ("export_round11_onnx.py", "model.py", "matched_gamma_data.py", "fjlrg_v2.py", "fjnrgb_profile.py", "dr100_independent_runtime_parity.py", "run_dr100_support_study.py"))
    paths.extend(path for path in sorted(I.ORT.iterdir()) if path.is_file() and path.suffix in (".mjs", ".wasm"))
    return {"schema": "final-heldout-runtime-parity-plan-v1", "bindings": {S.relative(path): S.sha(path) for path in paths}, "input_plan_sha256": S.sha(A.PLAN), "endpoints": {f"{s}/neutral": plan["evaluation_design"]["endpoint_fingerprints"][f"{s}/neutral"] for s in S.SEEDS}, "canary_case_ids": plan["canary_case_ids"], "real_cases_per_seed": 94, "synthetic_conditions": [100, 200, 400], "batch_size": BATCH_SIZE, "opset": 20, "native_tolerances": I.NATIVE, "browser_tolerances": I.BROWSER, "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__, "web": P.read(I.ORT.parent / "package.json")["version"]}, "scope": "Frozen treated route only. Both source policy canaries then all 94 verified final-held-out inputs, all three paired seeds, synthetic capture-condition checks. No target pixels, model selection or app change."}


def input_cases(plan, canaries):
    input_plan = S.read_committed(A.PLAN)
    manifest = S.read_json(A.LOCAL, expected_sha=input_plan["local_manifest_sha256"])[0]
    public = S.read_committed(INPUT_CANARIES if canaries else E.INPUT_PROOF)
    private = LOCAL_CANARIES if canaries else E.INPUT_LOCAL
    S.need(public["verified"] and public["plan_sha256"] == plan["input_plan_sha256"] and public["source_count"] == (2 if canaries else 94), "Required source inputs not independently verified")
    proofs = {r["case_id"]: r for r in S.read_json(private, expected_sha=public["local_proof_sha256"])[0]["rows"]}
    rows = [r for r in manifest["rows"] if (r["case_id"] in plan["canary_case_ids"]) == canaries]
    S.need(len(rows) == (2 if canaries else 92), "Runtime input roster differs")
    return manifest, proofs, rows, S.sha(INPUT_CANARIES if canaries else E.INPUT_PROOF)


def model_reference(plan, seed, folder):
    execution = S.read_committed(R.EXECUTION)
    support = S.read_committed(S.PLAN, execution["design_sha256"])
    scope = SimpleNamespace(plan=support, design_sha=execution["design_sha256"], readiness_sha=execution["pair_readiness_sha256"])
    checkpoint, digest = R.endpoint(scope, S.sha(R.EXECUTION), seed, "neutral")
    S.need(digest == plan["endpoints"][f"{seed}/neutral"], "Treated model endpoint differs")
    model = D.initialise(support, seed, torch.device("cpu"))
    model.load_state_dict(checkpoint["model"], strict=True)
    reference = InferenceWrapper(model.eval(), support["model_config"]).eval()
    graph = folder / "treated.onnx"
    evidence = folder / "graph.json"
    if not evidence.exists():
        exported = copy.deepcopy(model)
        replacements = replace_export_group_norms(exported)
        wrapper = InferenceWrapper(exported, support["model_config"]).eval()
        sample = torch.from_numpy(np.random.default_rng(11042).random((1, 3, 73, 111), dtype=np.float32))
        if graph.exists():
            graph.rename(graph.with_name(f"graph-incomplete-{uuid4().hex}.onnx"))
        with torch.inference_mode():
            torch.onnx.export(wrapper, (sample, torch.tensor([[0.5]], dtype=torch.float32)), graph,
                              opset_version=20, dynamo=False, external_data=False, input_names=["linear_rgb", "capture_dr_condition"], output_names=["corrected_linear_rgb"], dynamic_axes={"linear_rgb": {2: "height", 3: "width"}, "corrected_linear_rgb": {2: "height", 3: "width"}})
        onnx.checker.check_model(str(graph), full_check=True)
        S.write_once(evidence, {"endpoint_sha256": digest, "graph_sha256": S.sha(graph), "group_norm_replacements": replacements, "plan_sha256": S.sha(PLAN)})
    record = P.read(evidence)
    S.need(record["endpoint_sha256"] == digest and record["graph_sha256"] == S.sha(graph) and record["plan_sha256"] == S.sha(PLAN), "Export graph binding differs")
    return reference, graph, record


def vectors(rows, manifest, proofs, synthetic):
    for row in rows:
        image, _ = E.frame(row, manifest, proofs[row["case_id"]], "N")
        yield row["case_id"], np.ascontiguousarray(image.transpose(2, 0, 1)[None]), 400, row["kind"]
    if synthetic:
        small = np.random.default_rng(11042).random((1, 3, 73, 111), dtype=np.float32)
        for dr in (100, 200, 400):
            yield f"synthetic-dr{dr}", small, dr, "synthetic"


def native_batch(folder, reference, graph, record, seed, rows, manifest, proofs, proof_sha, synthetic):
    native = folder / "native-report.json"
    if native.exists():
        return
    if folder.exists():
        folder.rename(folder.with_name(f"{folder.name}-incomplete-{uuid4().hex}"))
    folder.mkdir(parents=True, exist_ok=True)
    local_graph = folder / "treated.onnx"
    S.need(not local_graph.exists(), "Incomplete prior batch requires inspection")
    shutil.copyfile(graph, local_graph)
    S.need(S.sha(local_graph) == record["graph_sha256"], "Copied graph differs")
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    cases, checks, synthetic_values = [], [], []
    for name, image, dr, origin in vectors(rows, manifest, proofs, synthetic):
        condition = np.array([[np.log2(dr / 100) / 2]], dtype=np.float32)
        with torch.inference_mode():
            expected = reference(torch.from_numpy(image), torch.from_numpy(condition)).numpy()
        actual = session.run(None, {"linear_rgb": image, "capture_dr_condition": condition})[0]
        difference = np.abs(actual - expected)
        maximum, average = float(difference.max()), float(difference.mean())
        passed = bool(np.isfinite(difference).all() and maximum <= I.NATIVE["max_abs"] and average <= I.NATIVE["mean_abs"])
        input_name, expected_name = f"{name}-input.f32", f"{name}-expected.f32"
        for filename, data in ((input_name, image), (expected_name, expected)):
            with (folder / filename).open("xb") as stream:
                stream.write(np.ascontiguousarray(data, dtype="<f4").tobytes())
        cases.append({"name": name, "shape": list(image.shape), "capture_dr": dr, "condition": float(condition.item()), "input": input_name, "input_sha256": S.sha(folder / input_name), "source": origin})
        checks.append({"name": name, "expected": expected_name, "expected_sha256": S.sha(folder / expected_name), "max_abs": maximum, "mean_abs": average, "passed": passed})
        if origin == "synthetic":
            synthetic_values.append(actual)
        print("TREATED_NATIVE_PARITY", seed, name, passed, flush=True)
    response = float(np.abs(synthetic_values[0] - synthetic_values[-1]).mean()) if synthetic else None
    S.need(response is None or response > 1e-5, "Treated graph lost capture DR response")
    E.write_atomic(native, {"format_version": 1, "opset": 20, "native_tolerances": I.NATIVE, "input_proof_sha256": proof_sha, "source_seals": {r["case_id"]: proofs[r["case_id"]]["seal_sha256"] for r in rows}, "cases": cases, "models": [{"seed": seed, "model": local_graph.name, "model_sha256": record["graph_sha256"], "checkpoint_sha256": record["endpoint_sha256"], "native_cases": checks, "synthetic_dr_response": response}], "passed": all(c["passed"] for c in checks)})


def checked_batch(folder, record, seed, rows, manifest, proofs, proof_sha, synthetic):
    native = P.read(folder / "native-report.json")
    names = [r["case_id"] for r in rows] + (["synthetic-dr100", "synthetic-dr200", "synthetic-dr400"] if synthetic else [])
    S.need(native["input_proof_sha256"] == proof_sha and native["source_seals"] == {r["case_id"]: proofs[r["case_id"]]["seal_sha256"] for r in rows}, "Native batch source seal or proof differs")
    S.need(native["passed"] and len(native["models"]) == 1 and [r["name"] for r in native["cases"]] == names, "Native parity coverage or thresholds differ")
    model = native["models"][0]
    S.need(model["seed"] == seed and model["checkpoint_sha256"] == record["endpoint_sha256"] and model["model_sha256"] == record["graph_sha256"] == S.sha(folder / model["model"]), "Native graph differs")
    for vector, check in zip(native["cases"], model["native_cases"], strict=True):
        S.need(vector["name"] == check["name"] and S.sha(folder / vector["input"]) == vector["input_sha256"] and S.sha(folder / check["expected"]) == check["expected_sha256"] and check["passed"] and check["max_abs"] <= I.NATIVE["max_abs"] and check["mean_abs"] <= I.NATIVE["mean_abs"], "Native parity bytes or thresholds differ")
    for (name, image, dr, origin), vector in zip(vectors(rows, manifest, proofs, synthetic), native["cases"], strict=True):
        S.need(name == vector["name"] and list(image.shape) == vector["shape"] and dr == vector["capture_dr"] and origin == vector["source"] and sha256(np.ascontiguousarray(image, dtype="<f4").tobytes()).hexdigest() == vector["input_sha256"], "Runtime vector does not match the verified source input")
    browser_path = folder / "browser-report.json"
    if browser_path.exists():
        previous = P.read(browser_path)
        if not previous["passed"] and any(provider.get("error") for provider in previous["providers"]):
            # Preserve incomplete runtime attempts. Numerical tolerance
            # failures stay sealed and cannot be replaced by a retry.
            S.need(not any(not case["passed"] for provider in previous["providers"] for model in provider.get("models", []) for case in model["cases"]), "Previous numerical browser parity failure")
            browser_path.rename(browser_path.with_name(f"browser-transient-{uuid4().hex}.json"))
    if not browser_path.exists():
        result = subprocess.run(["node", str(I.WEB), "--vector-dir", str(folder), "--ort-dir", str(I.ORT)], cwd=P.ROOT)
        S.need(result.returncode == 0, "Browser runtime parity failed")
    browser = P.read(browser_path)
    S.need(browser["passed"] and browser["tolerances"] == I.BROWSER and {p["provider"] for p in browser["providers"]} == {"wasm", "webgpu"}, "Browser provider parity differs")
    summaries = {"native": {"cases": len(names), "max_abs": max(c["max_abs"] for c in model["native_cases"]), "max_mean_abs": max(c["mean_abs"] for c in model["native_cases"])}}
    for provider in browser["providers"]:
        S.need(len(provider["models"]) == 1 and provider["models"][0]["seed"] == seed, "Browser model differs")
        checks = provider["models"][0]["cases"]
        S.need([c["name"] for c in checks] == names and all(c["passed"] and c["max_abs"] <= I.BROWSER["max_abs"] and c["mean_abs"] <= I.BROWSER["mean_abs"] for c in checks), "Browser coverage or thresholds differ")
        summaries[provider["provider"]] = {"cases": len(names), "max_abs": max(c["max_abs"] for c in checks), "max_mean_abs": max(c["mean_abs"] for c in checks)}
    return {"summary": summaries, "native_sha256": S.sha(folder / "native-report.json"), "browser_sha256": S.sha(browser_path)}


def run(plan, canaries):
    manifest, proofs, rows, proof_sha = input_cases(plan, canaries)
    public = CANARIES if canaries else REPORT
    S.need(not public.exists(), "Runtime parity report already exists")
    prior = None if canaries else S.read_committed(CANARIES)
    if prior is not None:
        S.need(prior["verified"] and prior["plan_sha256"] == S.sha(PLAN) and prior["input_proof_sha256"] == S.sha(INPUT_CANARIES), "Canary runtime proof differs")
        canary_rows = [r for r in manifest["rows"] if r["case_id"] in plan["canary_case_ids"]]
        canary_proofs = {r["case_id"]: r for r in S.read_json(LOCAL_CANARIES, expected_sha=S.read_committed(INPUT_CANARIES)["local_proof_sha256"])[0]["rows"]}
        S.need(all(canary_proofs[r["case_id"]]["seal_sha256"] == proofs[r["case_id"]]["seal_sha256"] for r in canary_rows), "Full verified inputs differ from runtime canaries")
    torch.set_num_threads(2)
    results = {}
    batches = [rows] if canaries else [rows[i:i+BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]
    for seed in S.SEEDS:
        folder = OUT / f"seed{seed}-neutral"
        folder.mkdir(parents=True, exist_ok=True)
        reference, graph, record = model_reference(plan, seed, folder)
        entries = []
        for index, batch in enumerate(batches):
            name = "canaries" if canaries else f"batch-{index+1:02d}"
            output = folder / name
            native_batch(output, reference, graph, record, seed, batch, manifest, proofs, proof_sha, canaries)
            entries.append(checked_batch(output, record, seed, batch, manifest, proofs, proof_sha, canaries))
            print("TREATED_BATCH_PARITY_PASS", seed, name, flush=True)
        if prior:
            verified = checked_batch(folder / "canaries", record, seed, canary_rows, manifest, canary_proofs, S.sha(INPUT_CANARIES), True)
            S.need(verified == prior["per_seed"][str(seed)]["batches"][0], "Runtime canary receipt changed")
            entries.insert(0, verified)
        aggregate = {provider: {"cases": sum(b["summary"][provider]["cases"] for b in entries), "max_abs": max(b["summary"][provider]["max_abs"] for b in entries), "max_mean_abs": max(b["summary"][provider]["max_mean_abs"] for b in entries)} for provider in ("native", "wasm", "webgpu")}
        S.need(all(v["cases"] == (5 if canaries else 97) for v in aggregate.values()), "Complete parity coverage differs")
        results[str(seed)] = {"summary": aggregate, "batches": entries, "graph_sha256": record["graph_sha256"]}
    E.write_atomic(public, {"schema": "final-heldout-treated-runtime-parity-v1", "verified": True, "plan_sha256": S.sha(PLAN), "input_proof_sha256": proof_sha, "real_cases_per_seed": 2 if canaries else 94, "synthetic_cases_per_seed": 3, "per_seed": results, "native_tolerances": I.NATIVE, "browser_tolerances": I.BROWSER, "scope": plan["scope"]})
    print("TREATED_RUNTIME_PARITY_PROOF", S.sha(public), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "canaries", "full"))
    args = parser.parse_args()
    if args.command == "design":
        S.write_once(PLAN, design())
        print("TREATED_PARITY_PLAN", S.sha(PLAN), flush=True)
    else:
        plan = S.read_committed(PLAN)
        S.need(plan == design(), "Runtime plan bindings differ")
        run(plan, args.command == "canaries")
