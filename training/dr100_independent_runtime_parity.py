"""Isolated native ONNX, Chromium WASM and WebGPU parity on the DR100 G routes."""

import argparse
import copy
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
import torch

import prepare_dr100_support_study as S
import prepare_dr100_independent_validation as P
import run_dr100_independent_validation as I
import run_dr100_support_study as R
import neutral_wb_study_data as D
import fjlrg_v2 as V
from export_round11_onnx import InferenceWrapper, replace_export_group_norms
from types import SimpleNamespace


CODE = Path(__file__).resolve()
PLAN = P.DIAG / "dr100-independent-runtime-parity-plan.json"
REPORT = P.DIAG / "dr100-independent-runtime-parity-verification.json"
OUT = P.OUTPUT / "runtime-parity"
WEB = P.ROOT / "scripts/verify-round11-onnx-web.mjs"
ORT = P.ROOT / "training/checkpoints/onnx-web-deps/node_modules/onnxruntime-web/dist"
NATIVE = {"max_abs": 1e-4, "mean_abs": 1e-5}
BROWSER = {"max_abs": 5e-4, "mean_abs": 5e-5}


def design():
    result = S.read_committed(I.REPORT)
    proof = S.read_committed(I.VERIFY)
    score = S.read_committed(I.SCORE_PLAN)
    S.need(result["completed"] and result["results"]["all_three_seeds_numeric_passed"] and proof["verified"]
           and proof["report_sha256"] == S.sha(I.REPORT) and proof["score_plan_sha256"] == S.sha(I.SCORE_PLAN), "Numeric gate not verified")
    files = [CODE, WEB, P.PLAN, I.SCORE_PLAN, I.REPORT, I.VERIFY, I.INPUT_PROOF,
             P.ROOT / "training/export_round11_onnx.py", P.ROOT / "training/model.py", P.ROOT / "training/matched_gamma_data.py",
             P.ROOT / "training/run_dr100_support_study.py", P.ROOT / "training/fjlrg_v2.py", ORT.parent / "package.json"]
    files.extend(path for path in sorted(ORT.iterdir()) if path.is_file() and path.suffix in (".mjs", ".wasm"))
    return {"schema": "dr100-independent-runtime-parity-plan-v1", "bindings": {S.relative(path): S.sha(path) for path in files},
            "numeric_report_sha256": S.sha(I.REPORT), "endpoints": {f"{s}/G": score["endpoint_fingerprints"][f"{s}/G"] for s in S.SEEDS},
            "native_tolerances": NATIVE, "browser_tolerances": BROWSER, "opset": 20, "dynamic_hw": True,
            "real_cases_per_seed": 20, "synthetic_capture_conditions": [100, 200, 400],
            "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__, "web": P.read(ORT.parent / "package.json")["version"]},
            "scope": "All three supported G endpoints, all 20 held-out DR100 inputs and three synthetic DR plane checks; local isolated export, no actual app change or model selection. Treated-branch runtime parity remains separate."}


def load_plan(expected):
    plan = S.read_committed(PLAN, expected)
    S.need(plan == design(), "Runtime parity plan or bindings changed")
    return plan


def cases():
    _, _, qualified = I.metadata()
    records = {r["case_id"]: r for r in P.read(I.PRIVATE_INPUT_PROOF)["rows"]}
    for row in qualified["rows"]:
        path = I.input_folder(row) / "G.fjlrg"
        expected = records[row["case_id"]]
        S.need(S.sha(path) == expected["G_sha256"] and S.sha(V.sidecar_path(path)) == expected["G_sidecar_sha256"], "Held-out parity input changed")
        frame = V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT, expected_source_sha256=row["raf_sha256"], expected_wasm_sha256=qualified["wasm_sha256"])
        yield row["case_id"], np.ascontiguousarray(frame.to_unit_float32().transpose(2, 0, 1)[None]), 100, "dr100Eval"
    small = np.random.default_rng(11042).random((1, 3, 73, 111), dtype=np.float32)
    for dr in (100, 200, 400):
        yield f"synthetic-dr{dr}", small, dr, "synthetic"


def export_seed(plan, seed):
    folder = OUT / f"seed{seed}-G"
    folder.mkdir(parents=True, exist_ok=True)
    native_report = folder / "native-report.json"
    S.need(not native_report.exists(), "Native parity already recorded")
    execution = S.read_committed(R.EXECUTION)
    support = S.read_committed(S.PLAN, execution["design_sha256"])
    scope = SimpleNamespace(plan=support, design_sha=execution["design_sha256"], readiness_sha=execution["pair_readiness_sha256"])
    checkpoint, digest = R.endpoint(scope, S.sha(R.EXECUTION), seed, "G")
    S.need(digest == plan["endpoints"][f"{seed}/G"], "Parity endpoint changed")
    model = D.initialise(support, seed, torch.device("cpu"))
    model.load_state_dict(checkpoint["model"], strict=True)
    reference = InferenceWrapper(model.eval(), support["model_config"]).eval()
    exported = copy.deepcopy(model)
    replacements = replace_export_group_norms(exported)
    wrapper = InferenceWrapper(exported, support["model_config"]).eval()
    sample = torch.from_numpy(np.random.default_rng(11042).random((1, 3, 73, 111), dtype=np.float32))
    model_path = folder / f"seed{seed}-G.onnx"
    S.need(not model_path.exists(), "Unexpected existing export file")
    with torch.inference_mode():
        torch.onnx.export(wrapper, (sample, torch.tensor([[0.5]], dtype=torch.float32)), model_path,
                          opset_version=20, dynamo=False, external_data=False,
                          input_names=["linear_rgb", "capture_dr_condition"], output_names=["corrected_linear_rgb"],
                          dynamic_axes={"linear_rgb": {2: "height", 3: "width"}, "corrected_linear_rgb": {2: "height", 3: "width"}})
    onnx.checker.check_model(str(model_path), full_check=True)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    vectors, checks, synthetic = [], [], []
    for name, image, dr, origin in cases():
        condition = np.array([[np.log2(dr / 100) / 2]], dtype=np.float32)
        with torch.inference_mode():
            expected = reference(torch.from_numpy(image), torch.from_numpy(condition)).numpy()
        actual = session.run(None, {"linear_rgb": image, "capture_dr_condition": condition})[0]
        error = np.abs(expected - actual)
        maximum, average = float(error.max()), float(error.mean())
        passed = bool(np.isfinite(error).all() and maximum <= NATIVE["max_abs"] and average <= NATIVE["mean_abs"])
        input_name, expected_name = f"{name}-input.f32", f"{name}-expected.f32"
        for filename, data in ((input_name, image), (expected_name, expected)):
            with (folder / filename).open("xb") as stream:
                stream.write(np.ascontiguousarray(data, dtype="<f4").tobytes())
        vectors.append({"name": name, "shape": list(image.shape), "capture_dr": dr, "condition": float(condition.item()), "input": input_name,
                        "input_sha256": S.sha(folder / input_name), "source": origin})
        checks.append({"name": name, "expected": expected_name, "expected_sha256": S.sha(folder / expected_name), "max_abs": maximum, "mean_abs": average, "passed": passed})
        if origin == "synthetic":
            synthetic.append(actual)
        print("NATIVE_PARITY", seed, name, passed, flush=True)
    sensitivity = float(np.abs(synthetic[0] - synthetic[-1]).mean())
    S.need(sensitivity > 1e-5, "Export lost meaningful capture DR response")
    report = {"format_version": 1, "opset": 20, "native_tolerances": NATIVE, "cases": vectors,
              "models": [{"seed": seed, "model": model_path.name, "model_sha256": S.sha(model_path), "checkpoint_sha256": digest,
                          "native_cases": checks, "export_group_norm_replacements": replacements, "synthetic_dr_response": sensitivity}],
              "passed": all(row["passed"] for row in checks)}
    S.write_once(native_report, report)
    S.need(report["passed"], "Native ONNX parity failed")
    return folder


def checked_native(folder, seed, plan):
    report = P.read(folder / "native-report.json")
    expected_names = {f"case-{i:02d}" for i in range(1, 21)} | {f"synthetic-dr{dr}" for dr in (100, 200, 400)}
    S.need(report["passed"] and set(row["name"] for row in report["cases"]) == expected_names and len(report["cases"]) == 23
           and len(report["models"]) == 1, "Native parity coverage differs")
    model = report["models"][0]
    S.need(model["seed"] == seed and model["checkpoint_sha256"] == plan["endpoints"][f"{seed}/G"]
           and model["model_sha256"] == S.sha(folder / model["model"]) and len(model["native_cases"]) == 23, "Native parity endpoint differs")
    for row, entry in zip(report["cases"], model["native_cases"], strict=True):
        S.need(row["name"] == entry["name"] and S.sha(folder / row["input"]) == row["input_sha256"]
               and S.sha(folder / entry["expected"]) == entry["expected_sha256"] and entry["passed"]
               and entry["max_abs"] <= NATIVE["max_abs"] and entry["mean_abs"] <= NATIVE["mean_abs"], "Native vector or tolerance differs")
    return report


def run(plan, expected):
    S.need(not REPORT.exists(), "Runtime parity already verified")
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in S.SEEDS:
        folder = OUT / f"seed{seed}-G"
        if not (folder / "native-report.json").exists():
            export_seed(plan, seed)
        native = checked_native(folder, seed, plan)
        browser_file = folder / "browser-report.json"
        if not browser_file.exists():
            process = subprocess.run(["node", str(WEB), "--vector-dir", str(folder), "--ort-dir", str(ORT)], cwd=P.ROOT)
            S.need(process.returncode == 0, "Chromium parity failed")
        browser = P.read(browser_file)
        S.need(browser["passed"] and browser["tolerances"] == BROWSER and {p["provider"] for p in browser["providers"]} == {"wasm", "webgpu"}, "Browser parity failed")
        checked_native(folder, seed, plan)
        per_provider = {}
        for provider in browser["providers"]:
            entries = provider["models"]
            S.need(len(entries) == 1 and entries[0]["seed"] == seed and len(entries[0]["cases"]) == 23
                   and {r["name"] for r in entries[0]["cases"]} == {r["name"] for r in native["cases"]}, "Browser vector coverage differs")
            rows = entries[0]["cases"]
            S.need(all(row["passed"] and row["max_abs"] <= BROWSER["max_abs"] and row["mean_abs"] <= BROWSER["mean_abs"] for row in rows), "Browser tolerance exceeded")
            per_provider[provider["provider"]] = {"cases": len(rows), "max_abs": max(row["max_abs"] for row in rows), "max_mean_abs": max(row["mean_abs"] for row in rows)}
        rows = native["models"][0]["native_cases"]
        results[str(seed)] = {"native": {"cases": 23, "max_abs": max(row["max_abs"] for row in rows), "max_mean_abs": max(row["mean_abs"] for row in rows)},
                              "browser": per_provider, "local_native_report_sha256": S.sha(folder / "native-report.json"), "local_browser_report_sha256": S.sha(browser_file)}
        print("HELDOUT_RUNTIME_PARITY_PASS", seed, flush=True)
    S.write_once(REPORT, {"schema": "dr100-independent-runtime-parity-verification-v1", "verified": True,
                         "plan_sha256": expected, "numeric_report_sha256": plan["numeric_report_sha256"], "per_seed": results,
                         "native_tolerances": NATIVE, "browser_tolerances": BROWSER, "real_heldout_cases_per_seed": 20,
                         "scope": plan["scope"]})
    print("INDEPENDENT_DR100_RUNTIME_PARITY_VERIFIED", S.sha(REPORT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "run"))
    parser.add_argument("--plan-sha")
    args = parser.parse_args()
    if args.command == "design":
        S.write_once(PLAN, design())
        print("DR100_RUNTIME_PARITY_PLAN", S.sha(PLAN), flush=True)
    else:
        S.need(bool(args.plan_sha), "Expected parity plan SHA required")
        run(load_plan(args.plan_sha), args.plan_sha)
