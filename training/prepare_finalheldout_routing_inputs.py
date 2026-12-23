"""Freeze source-only finalHeldOut inputs and verify saved bytes independently."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

import fjlrg_v2 as V
import fjnrgb_profile as F
import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_routing_readiness as R


LOCAL = P.OUTPUT / "final-heldout-input-manifest.json"
PLAN = P.DIAG / "final-heldout-routing-input-plan.json"
FOLDERS = P.OUTPUT / "final-heldout-inputs"
CODE = P.ROOT / "training/prepare_finalheldout_routing_inputs.py"
WASM = P.ROOT / "node_modules/libraw-wasm/dist/libraw.wasm"


def decoder_equivalence():
    directory = P.ROOT / "scripts/lib"
    old = (directory / "decode-provia-v2-research.mjs").read_text()
    new = (directory / "decode-finalheldout-v2.mjs").read_text()
    new = re.sub(r"  +// FINAL_HELDOUT_(SCOPE|NATIVE)_BEGIN\n.*?  +// FINAL_HELDOUT_\1_END\n", "", new, flags=re.S)
    new = new.replace("/** Evaluation-only v2 G/W decoder for the exact finalHeldOut scope. */", old.splitlines()[0])
    new = new.replace("decodeFinalHeldOutRaw", "decodeResearchRaw").replace("capture_dynamic_range_source:scene.capture_dynamic_range_source", "capture_dynamic_range_source:'frozen approved train manifest captureDynamicRange'")
    S.need(new == old, "G/W decoder changed outside evaluation guards and provenance")
    old = (directory / "decode-fjnrgb-profile-development.mjs").read_text()
    new = (directory / "decode-fjnrgb-profile-finalheldout.mjs").read_text()
    def body(source):
        return source[source.index("export const ARMS"):]
    normalized = body(new).replace('"finalHeldOut"', '"development"').replace("final-held-out", "development").replace("FinalHeldOut", "Development")
    normalized = normalized.replace("Strict frozen development source contract", "Strict frozen DEVELOPMENT-source contract")
    normalized = normalized.replace("finalHeldOut sources only (other roles refused; never relabel)", "development sources only (fit/protected roles refused; never relabel)")
    S.need(normalized == body(old), "P decoder changed outside evaluation role and entry names")


def prepare():
    decoder_equivalence()
    ready = S.read_committed(R.REPORT)
    route = S.read_committed(P.ROUTE_PLAN)
    dr100 = S.read_committed(P.DIAG / "dr100-independent-validation-plan.json")
    inventory = S.read_json(R.PRIVATE, expected_sha=ready["local_inventory_sha256"])[0]
    metadata = S.read_json(R.METADATA, expected_sha=ready["local_metadata_sha256"])[0]
    S.need(len(inventory["rows"]) == len(metadata["rows"]) == 94 and ready["source_policy_counts"] == {"P": 92, "W": 2}, "Held-out roster differs")
    S.need(S.sha(WASM) == dr100["bindings"][S.relative(WASM)], "WASM differs from verified DR100 decoder")
    rows = []
    for item, reading in zip(inventory["rows"], metadata["rows"]):
        policy, meta = item["source_policy"], reading["metadata"]
        S.need((item["case_id"], item["name"], item["source_sha256"], item["source_path"]) == (reading["case_id"], reading["name"], reading["raf_sha256"], reading["path"]), "Inventory and metadata disagree")
        dev, auto = (meta["fuji"][key] for key in ("developmentDynamicRange", "autoDynamicRange"))
        S.need(policy["capture_dr"] == 400 and dev in (400, None) and auto in (400, None) and 400 in (dev, auto), "Capture DR differs")
        origin = "DevelopmentDynamicRange and AutoDynamicRange agree" if dev == auto else "DevelopmentDynamicRange" if dev is not None else "AutoDynamicRange"
        source = policy["source"]
        row = {"case_id": item["case_id"], "name": item["name"], "path": item["source_path"], "raf_sha256": item["source_sha256"], "role": "finalHeldOut", "kind": policy["kind"], "capture_dynamic_range": 400, "capture_dynamic_range_source": origin, **source}
        row["G_options"] = V.canonical_options(V.CONTRACT_ASSHOT, source["cam_mul"])
        if row["kind"] == "W":
            S.need(row["source_wb_mode"] == 0, "W must have Auto WB")
            row["N_options"] = V.canonical_options(V.CONTRACT_AUTOWB, source["auto_rgbg"])
        else:
            S.need((row["kind"], row["source_wb_mode"], row["source_kelvin"], row["source_wb_fine_tune_raw"]) == ("P", 4080, 6600, [20, -60]), "P source profile differs")
        rows.append(row)
    S.need(Counter(row["kind"] for row in rows) == {"P": 92, "W": 2}, "Source counts differ")
    S.write_once(LOCAL, {"schema": "final-heldout-routing-input-manifest-v1", "scope": "finalHeldOut", "wasm_sha256": S.sha(WASM), "rows": rows})
    canaries = [min((r for r in rows if r["kind"] == kind), key=lambda r: S.digest(["final-heldout-input-canary-v1", r["raf_sha256"]]))["case_id"] for kind in ("P", "W")]
    paths = [CODE, R.REPORT, R.PLAN, P.ROUTE_PLAN, P.ROUTE_VERIFY, P.DIAG / "dr100-independent-validation-verification.json", P.DIAG / "dr100-independent-runtime-parity-verification.json"]
    paths.extend(P.ROOT / "scripts" / name for name in ("export-finalheldout-routing-inputs.mjs", "lib/decode-finalheldout-v2.mjs", "lib/decode-fjnrgb-profile-finalheldout.mjs", "lib/decode-provia-v2-research.mjs", "lib/decode-fjnrgb-profile-development.mjs", "lib/fjlrg-v2.mjs", "lib/fjnrgb-profile.mjs", "lib/raf-wb-coefficients.mjs"))
    paths.extend(P.ROOT / "training" / name for name in ("fjlrg_v2.py", "fjnrgb_profile.py"))
    paths.extend(WASM.parent / name for name in ("index.js", "worker.js", "libraw.js", "libraw.wasm"))
    S.write_once(PLAN, {"schema": "final-heldout-routing-input-plan-v1", "local_manifest_sha256": S.sha(LOCAL), "scope_version": ready["scope_version"], "bindings": {S.relative(path): S.sha(path) for path in paths}, "canary_case_ids": canaries, "source_counts": {"P": 92, "W": 2}, "source_text_equivalence_passed": True,
                        "evaluation_design": {"seeds": route["seeds"], "endpoint_fingerprints": route["endpoints"], "combined_counts": {"G": 20, "P": 92, "W": 2}, "comparison": "Same-seed supported G versus the frozen routed endpoint. G identity route is identical. Equal weight per scene per seed; 94 treated DR400 and 20 already evaluated identity DR100 scenes.", "numeric_screen": {"pooled_mean_dE00_delta_max": -0.25, "each_seed_mean_dE00_delta_strict_max": 0.0, "pooled_mean_scene_p95_delta_max": 0.0, "treated_pooled_mean_dE00_delta_strict_max": 0.0, "identity_each_seed_mean_dE00_delta_max": 0.1, "zero_per_scene_linear_l1_regressions_vs_as_shot_identity": True}, "limits": "Two single-session cohorts; W only two scenes; DR200 absent. No model selection, fitting, or release approval. Report P and W separately. Original release gate remains independently applicable."},
                        "scope": "Source-only G, explicit as-shot control, N/W or N/P treatment and independent treatment repeat. No TIFF pixel reads or scoring in this stage."})
    print("FINAL_INPUT_PLAN", S.sha(PLAN), flush=True)


def verify_row(row, manifest, plan_sha):
    folder = FOLDERS / row["case_id"]
    seal = P.read(folder / "seal.json")
    S.need(seal["plan_sha256"] == plan_sha and seal["case_id"] == row["case_id"] and seal["source_sha256"] == row["raf_sha256"] and seal["kind"] == row["kind"] and set(seal["arms"]) == {"G", "C", "N", "R"}, "Source seal differs")
    payloads = {}
    for arm, info in seal["arms"].items():
        profile = row["kind"] == "P" and arm in ("N", "R")
        raw_control = row["kind"] == "P" and arm == "C"
        extension = ".u16le" if raw_control else ".fjnrgb" if profile else ".fjlrg"
        S.need(info["extension"] == extension, "Arm extension differs")
        path = folder / (arm + extension)
        strips = folder / f"{arm}-strips.u16le"
        S.need(S.sha(path) == info["sha256"] and S.sha(strips) == info["strips_sha256"], "Saved arm/strip bytes differ")
        width, height = info["native_size"]
        working = V.expected_working_size(width, height)
        strip_rows = list(range(64, height, 128))
        S.need(info["working_size"] == list(working) and info["stripRows"] == strip_rows and strips.stat().st_size == len(strip_rows) * width * 6, "Native/working dimensions or strip coverage differ")
        source = info["source_coefficients"]
        S.need(source.get("auto_rgbg", source.get("autoRgbg")) == row["auto_rgbg"] and source.get("as_shot_cam_mul", source.get("asShotCamMul")) == row["cam_mul"], "Source coefficient evidence differs")
        if raw_control:
            options = F.canonical_options()
            options["userMul"] = row["cam_mul"][:3] + [row["cam_mul"][1]]
            payload = path.read_bytes()
            S.need(info["sidecar_sha256"] is None and len(payload) == working[0] * working[1] * 6, "Raw control size differs")
        else:
            sidecar = path.with_name(path.name + ".json")
            S.need(S.sha(sidecar) == info["sidecar_sha256"], "Saved provenance differs")
            options = F.canonical_options() if profile else row["G_options"] if arm in ("G", "C") else row["N_options"]
            kwargs = {"expected_source_sha256": row["raf_sha256"], "expected_wasm_sha256": manifest["wasm_sha256"]}
            decoded = F.load(path, **kwargs) if profile else V.load_fjlrg_v2(path, expected_contract=V.CONTRACT_ASSHOT if arm in ("G", "C") else V.CONTRACT_AUTOWB, **kwargs)
            p = decoded.provenance
            S.need(all(p[key] == row[key] for key in ("source_wb_mode", "source_kelvin", "source_wb_fine_tune_raw", "capture_dynamic_range", "capture_dynamic_range_source")) and p["decoded_native_size"] == info["native_size"] and p["options_json"] == info["options_json"] and p["declared_options"] == options and (decoded.width, decoded.height) == working, "Declared camera/decoder metadata differs")
            if not profile:
                S.need(p["wb_source"]["levels_rgbg"] == row["cam_mul" if arm in ("G", "C") else "auto_rgbg"], "WB levels differ")
            payload = decoded.rgb_uint16.astype("<u2", copy=False).tobytes()
        S.need(json.loads(info["options_json"]) == options and sha256(info["options_json"].encode()).hexdigest() == info["options_sha256"] and sha256(payload).hexdigest() == info["working_payload_sha256"] and re.fullmatch(r"[0-9a-f]{64}", info["native_sha256"]), "Options or saved RGB payload differ")
        payloads[arm] = payload
    for first, second, keys in (("G", "C", ("native_sha256", "working_payload_sha256", "strips_sha256", "native_size", "working_size")), ("N", "R", ("sha256", "sidecar_sha256", "native_sha256", "working_payload_sha256", "strips_sha256", "native_size", "working_size", "options_json"))):
        S.need(all(seal["arms"][first][key] == seal["arms"][second][key] for key in keys) and payloads[first] == payloads[second], "Control or independent repeat differs")
    source_path = Path(row["path"])
    S.need(source_path.is_file() and source_path.resolve(strict=True) == source_path, "External source path is missing or aliased")
    with source_path.open("rb") as stream:
        source_digest = file_digest(stream, "sha256").hexdigest()
    S.need(seal["arms"]["N"]["native_size"] == seal["arms"]["G"]["native_size"] and source_digest == row["raf_sha256"], "Source or arm geometry differs")
    return {"case_id": row["case_id"], "seal_sha256": S.sha(folder / "seal.json"), "treatment_payload_differs_from_G": payloads["N"] != payloads["G"]}


def verify(canaries):
    plan = S.read_committed(PLAN)
    manifest = S.read_json(LOCAL, expected_sha=plan["local_manifest_sha256"])[0]
    for rel, digest in plan["bindings"].items():
        S.need(S.sha(P.ROOT / rel) == digest, "Bound decoder or evaluation evidence changed")
    rows = [r for r in manifest["rows"] if not canaries or r["case_id"] in plan["canary_case_ids"]]
    S.need(len(rows) == (2 if canaries else 94), "Verification scope differs")
    proofs = []
    for row in rows:
        proofs.append(verify_row(row, manifest, S.sha(PLAN)))
        print("FINAL_INPUT_VERIFIED", len(proofs), len(rows), flush=True)
    suffix = "canaries" if canaries else "verification"
    local = P.OUTPUT / f"final-heldout-routing-input-{suffix}.json"
    public = P.DIAG / f"final-heldout-routing-input-{suffix}.json"
    S.write_once(local, {"plan_sha256": S.sha(PLAN), "rows": proofs})
    S.write_once(public, {"schema": f"final-heldout-routing-input-{suffix}-v1", "verified": True, "plan_sha256": S.sha(PLAN), "source_count": len(rows), "source_policy_counts": dict(Counter(r["kind"] for r in rows)), "exact_as_shot_controls": len(rows), "exact_treatment_repeats": len(rows), "treatments_differing_from_G": sum(r["treatment_payload_differs_from_G"] for r in proofs), "local_proof_sha256": S.sha(local), "scope": "Independent Python verifies saved codecs, sidecars, strips, working RGB, options and source/WASM binding. Full native hashes are browser-reported. No target scoring."})
    print("FINAL_INPUT_PROOF", S.sha(public), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify-canaries", "verify-all"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    else:
        verify(args.command == "verify-canaries")
