"""Preflight and exact RGB-strip verification for the isolated DR100 repeat folders."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import tifffile

from cuban_exports import read_settings
from tiff_wb_header import read_wb_header


ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "training/diagnostics"
PLAN = DIAG / "dr100-candidate-reference-exact-repeat-plan.json"
REFERENCES = ROOT / "calibration-input/dr100-candidate-references"
STAGE = REFERENCES / "repeat-preflight"
NAMES = tuple(f"DSCF{i}.RAF" for i in range(1424, 1441, 2))
PASS_NAMES = ("pass-a", "pass-b")
BINDINGS = (
    DIAG / "dr100-candidate-reference-manifest.json",
    DIAG / "dr100-candidate-reference-verification.json",
    DIAG / "dr100-candidate-reference-repeat-protocol-draft.json",
    DIAG / "dr100-candidate-reference-offline-readiness.json",
    DIAG / "dr100-candidate-reference-boundary.json",
    DIAG / "dr100-candidate-reference-standalone-pixel-comparison.json",
    ROOT / "training/verify_dr100_candidate_repeats.py",
    ROOT / "training/cuban_exports.py",
    ROOT / "training/tiff_wb_header.py",
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def relative(path):
    return str(path.relative_to(ROOT))


def regular_file(path):
    need(path.is_file() and path.resolve(strict=True) == path, f"Missing file or alias refused: {relative(path)}")
    return path


def sha(path):
    with regular_file(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_json(path, expected_sha=None, committed=False):
    content = regular_file(path).read_bytes()
    actual_sha = sha256(content).hexdigest()
    if expected_sha is not None:
        need(actual_sha == expected_sha, f"SHA-256 changed: {relative(path)}")
    if committed:
        head = subprocess.check_output(["git", "show", f"HEAD:{relative(path)}"], cwd=ROOT)
        need(content == head, f"Expected committed bytes: {relative(path)}")
    return json.loads(content), actual_sha


def context():
    plan, plan_sha = read_json(PLAN, committed=True)
    need(plan["rule"] == "exact_native_rgb_strip_sha256" and tuple(plan["coverage"]) == NAMES,
         "Exact rule or source coverage changed")
    need(plan["training_admission"] is False and plan["protected_access"] is False, "Scope changed")
    need(set(plan["bindings"]) == {relative(p) for p in BINDINGS}, "Unexpected plan bindings")
    for path in BINDINGS:
        need(sha(path) == plan["bindings"][relative(path)], f"Binding changed: {relative(path)}")
    acquisition, _ = read_json(BINDINGS[0])
    references, _ = read_json(BINDINGS[1])
    readiness, _ = read_json(BINDINGS[3])
    receipt, _ = read_json(STAGE / "local-preflight-receipt.json", readiness["staging"]["sha256"])
    profiles, _ = read_json(REFERENCES / "batch-profile-record.json", receipt["profile_record_sha256"])
    need(receipt["profile_record_sha256"] == references["batch_profile_record_sha256"], "Profile record differs")
    need(references["reference_manifest_sha256"] == plan["bindings"][relative(BINDINGS[0])], "Wrong acquisition evidence")
    need(plan["renderer"] == readiness["renderer"]["expected"] == references["renderer"], "Expected renderer changed")
    need(tuple(x["name"] for x in receipt["rows"]) == tuple(x["name"] for x in acquisition["scenes"]) == NAMES,
         "Staged source list differs")
    need(tuple(x["name"] for x in references["rows"]) == tuple(x["source"] for x in profiles["rows"]) == NAMES,
         "Reference or profile coverage differs")
    for staged, source, profile in zip(receipt["rows"], acquisition["scenes"], profiles["rows"], strict=True):
        need(staged["source_sha256"] == source["raf_sha256"] == profile["raf_sha256"], "Source SHA differs")
        need(staged["profile_sha256"] == profile["profile_sha256"], "Source profile SHA differs")
    return plan, plan_sha, receipt["rows"], references["rows"], profiles["settings"]


def verify_folder(row, pass_name, fresh):
    stem = Path(row["name"]).stem
    folder = STAGE / stem / pass_name
    raw = folder / row["name"]
    profile = folder / f"{stem}.FP2"
    tiff = folder / f"{stem}.tif"
    output_profile = folder / f"{stem}.FP4"
    need(folder.is_dir() and folder.resolve(strict=True) == folder, f"Invalid staging folder: {relative(folder)}")
    pass_row = row["passes"][PASS_NAMES.index(pass_name)]
    need(pass_row == {"folder": relative(folder), "raw": relative(raw), "profile": relative(profile),
                      "fresh_tiff_destination": relative(tiff)}, "Staging receipt paths differ")
    wanted = {raw.name, profile.name} if fresh else {raw.name, profile.name, tiff.name, output_profile.name}
    seen = {p.name for p in folder.iterdir() if not p.name.startswith("._")}
    need(seen == wanted, f"Unexpected or incomplete files in {relative(folder)}")
    need(sha(raw) == row["source_sha256"], f"RAF hash changed: {relative(raw)}")
    if fresh:
        need(sha(profile) == row["profile_sha256"], f"Input profile changed: {relative(profile)}")
    return tiff, output_profile


def verify_profile(path, name, settings):
    data = regular_file(path).read_bytes()
    group = ET.fromstring(data).find("PropertyGroup")
    need(group is not None and group.attrib.get("device") == "X100VI", "Output profile device differs")
    need(group.findtext("SourceFileName") == name and group.findtext("Fileerror") == "NONE", "Output profile source failed")
    bad = [key for key, value in settings.items() if key != "PortraitEnhancer" and group.findtext(key) != value]
    need(not bad and group.findtext("PortraitEnhancer") == "", f"Output profile fields differ: {bad or ['PortraitEnhancer']}")
    return sha256(data).hexdigest()


def verify_tiff(path, expected, icc_sha):
    path = regular_file(path)
    original = path.stat()
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        height, width = expected["height"], expected["width"]
        need(page.shape == (height, width, 3) and page.dtype.name == "uint16", "TIFF size or sample dtype differs")
        need(page.photometric.name == "RGB" and page.compression.name == "NONE" and page.planarconfig.name == "CONTIG",
             "TIFF format differs")
        need(page.tags["Orientation"].value == expected["orientation"] and tif.byteorder == expected["byte_order"],
             "TIFF orientation or byte order differs")
        need(tuple(page.tags["BitsPerSample"].value) == (16, 16, 16) and not page.extrasamples and not page.is_tiled,
             "Expected exactly three 16-bit samples per pixel")
        need(page.predictor == page.fillorder == page.sampleformat == 1, "TIFF sample encoding differs")
        need(len(page.dataoffsets) == len(page.databytecounts) == 1, "Expected one primary RGB strip")
        offset, length = page.dataoffsets[0], page.databytecounts[0]
        need(8 <= offset <= 32 << 20 and length == height * width * 6 and offset + length == original.st_size,
             "TIFF is incomplete or has an unexpected RGB strip layout")
        need(sha256(page.tags[34675].value).hexdigest() == icc_sha, "TIFF ICC profile differs")
    wb = read_wb_header(path)
    for name in ("WhiteBalance", "ColorTemperature", "WBFineTune", "WBLevelR", "WBLevelG", "WBLevelB"):
        need(wb[name] == expected["settings"].get(name), f"TIFF WB metadata differs: {name}")
    need(read_settings(path) == expected["settings"], "TIFF rendered recipe or capture metadata differs")
    full, strip = sha256(), sha256()
    with path.open("rb") as f:
        header = f.read(offset)
        need(len(header) == offset, "Truncated TIFF prefix")
        full.update(header)
        remaining = length
        while remaining:
            block = f.read(min(remaining, 4 << 20))
            need(bool(block), "Truncated RGB strip")
            remaining -= len(block)
            full.update(block)
            strip.update(block)
        need(not f.read(1), "Unexpected data after RGB strip")
    final = path.stat()
    need((original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns) ==
         (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns), "TIFF changed during verification")
    return {"file": relative(path), "sha256": full.hexdigest(), "rgb_strip_sha256": strip.hexdigest()}


def pair_status(exports):
    need(len(exports) in (1, 2), "Expected one completed export or a pair")
    if len(exports) == 1:
        return "single_pass_integrity_verified"
    if exports[0]["rgb_strip_sha256"] == exports[1]["rgb_strip_sha256"]:
        return "exact_pair_pass"
    return "hold_rgb_strip_mismatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="Verify all 18 folders and require fresh destinations")
    ready = commands.add_parser("ready", help="Verify one fresh destination before conversion")
    ready.add_argument("name", choices=NAMES)
    ready.add_argument("pass_name", choices=PASS_NAMES)
    verifier = commands.add_parser("verify", help="Verify completed isolated TIFF outputs")
    verifier.add_argument("name", choices=NAMES)
    verifier.add_argument("pass_name", choices=(*PASS_NAMES, "pair"))
    args = parser.parse_args()
    plan, plan_sha, rows, references, settings = context()
    if args.command == "preflight":
        for row in rows:
            for pass_name in PASS_NAMES:
                verify_folder(row, pass_name, fresh=True)
        print(json.dumps({"status": "offline_preflight_verified", "plan_sha256": plan_sha, "fresh_folders": 18}))
        return 0
    index = NAMES.index(args.name)
    row = rows[index]
    if args.command == "ready":
        verify_folder(row, args.pass_name, fresh=True)
        print(json.dumps({"status": "fresh_destination_verified", "plan_sha256": plan_sha,
                          "name": args.name, "pass": args.pass_name}))
        return 0
    renderer, _ = read_json(STAGE / "renderer-observation.json")
    need(renderer == {"schema": "dr100-repeat-renderer-observation-v1", "plan_sha256": plan_sha,
                      "renderer": plan["renderer"], "observed_before_first_export": True},
         "Renderer observation missing or differs from plan")
    passes = PASS_NAMES if args.pass_name == "pair" else (args.pass_name,)
    exports = []
    file_ids = set()
    for pass_name in passes:
        tiff, profile = verify_folder(row, pass_name, fresh=False)
        st = regular_file(tiff).stat()
        identity = (st.st_dev, st.st_ino)
        need(st.st_nlink == 1 and identity not in file_ids, "Repeated or linked TIFF file refused")
        file_ids.add(identity)
        profile_sha = verify_profile(profile, args.name, settings)
        exports.append({**verify_tiff(tiff, references[index]["tiff"], plan["icc_sha256"]),
                        "pass": pass_name, "output_profile_sha256": profile_sha})
    status = pair_status(exports)
    print(json.dumps({"status": status, "name": args.name, "plan_sha256": plan_sha, "exports": exports,
                      "training_admission": False, "protected_access": False}, indent=2))
    return 2 if status == "hold_rgb_strip_mismatch" else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, IndexError, TypeError, ET.ParseError, subprocess.CalledProcessError) as exc:
        sys.exit(f"HOLD: {exc}")
