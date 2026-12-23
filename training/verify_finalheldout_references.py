"""Check staged camera TIFFs with the frozen neutral reference settings.

Original references and staging exports are read-only. Qualified new copies
and detailed checks remain local to the independent evaluation directory.
"""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET

import tifffile
from PIL import Image

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_routing_readiness as R


DEST = P.OUTPUT / "final-heldout-references"
PRIVATE = P.OUTPUT / "final-heldout-qualified-references.json"
PUBLIC = P.DIAG / "final-heldout-reference-verification.json"
SETTINGS = P.CAL / "dr100-candidate-references/batch-profile-record.json"
REPEAT = P.DIAG / "dr100-candidate-reference-exact-repeat-plan.json"


def digest_file(path):
    S.need(path.is_file() and path.resolve(strict=True) == path, "Missing or aliased reference artifact")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_output_profile(path, name, settings):
    S.need(path.is_file() and path.resolve(strict=True) == path, "Missing or aliased output profile")
    data = path.read_bytes()
    group = ET.fromstring(data).find("PropertyGroup")
    S.need(group is not None and group.attrib.get("device") == "X100VI" and group.findtext("SourceFileName") == name and group.findtext("Fileerror") == "NONE", "Output profile source or camera differs")
    S.need(all(group.findtext(key) == value for key, value in settings.items() if key != "PortraitEnhancer") and group.findtext("PortraitEnhancer") == "", "Output profile settings differ")
    return sha256(data).hexdigest()


def verify_source_header(raw, item, metadata):
    S.need(digest_file(raw) == item["source_sha256"], "Reference source fingerprint changed")
    preview = metadata["metadata"]["preview"]
    segment = preview["exifSegment"]
    offset, length = segment["offset"], segment["length"]
    S.need(8 <= length <= 65535 and preview["jpegOffset"] <= offset and offset + 2 + length <= preview["jpegOffset"] + preview["jpegLength"], "Frozen EXIF metadata segment differs")
    with raw.open("rb") as stream:
        stream.seek(offset)
        header = stream.read(4)
        S.need(header[:2] == b"\xff\xe1" and int.from_bytes(header[2:], "big") == length, "EXIF marker differs")
        payload = stream.read(length - 2)
    S.need(len(payload) == length - 2 and payload.startswith(b"Exif\0\0"), "EXIF payload incomplete")
    exif = Image.Exif()
    exif.load(payload)
    tags = exif.get_ifd(34665)
    expected = metadata["metadata"]["exif"]
    orientation, subsecond = exif.get(274), tags.get(37521)
    S.need(orientation in (1, 3, 6, 8) and exif.get(272) == expected["model"] and tags.get(36867) == expected["dateTimeOriginal"] and subsecond is not None and str(subsecond) == str(expected["subSecTimeOriginal"]), "Source EXIF orientation, identity or subsecond differs")
    return orientation, str(subsecond)


def verify_staged_source(raw, item, metadata):
    """Allow only a single XMP rating digit changed in the disposable copy.

    Normalize that byte while hashing the entire file. The immutable original
    must still match its frozen SHA-256, and every other byte must match it.
    """
    actual = digest_file(raw)
    expected = item["source_sha256"]
    if actual == expected:
        return raw, {"staged_source_sha256": actual, "copy_difference": "exact"}
    original = Path(item["source_path"])
    S.need(digest_file(original) == expected and original.stat().st_size == raw.stat().st_size, "Original source changed or staging size differs")
    identifier = b"http://ns.adobe.com/xap/1.0/\0"
    pattern = re.compile(rb"<xmp:Rating>([0-5])</xmp:Rating>")
    offsets = []
    with original.open("rb") as stream:
        for segment in metadata["metadata"]["preview"]["segments"]:
            if segment["marker"] != "0xffe1" or segment.get("exif"):
                continue
            offset, length = segment["offset"], segment["length"]
            S.need(2 <= length <= 65535, "Invalid XMP segment length")
            stream.seek(offset)
            header = stream.read(4)
            S.need(header[:2] == b"\xff\xe1" and int.from_bytes(header[2:], "big") == length, "Frozen APP1 segment differs")
            payload = stream.read(length - 2)
            S.need(len(payload) == length - 2, "Truncated APP1 segment")
            if payload.startswith(identifier):
                offsets.extend((offset + 4 + match.start(1), match.group(1)) for match in pattern.finditer(payload))
    S.need(len(offsets) == 1, "Cannot identify a unique bounded source XMP rating digit")
    position, original_rating = offsets[0]
    normalized = sha256()
    with raw.open("rb") as stream:
        offset = 0
        while block := stream.read(4 << 20):
            if offset <= position < offset + len(block):
                index = position - offset
                rating = block[index:index + 1]
                S.need(rating in tuple(bytes([digit]) for digit in b"012345") and rating != original_rating, "Invalid or unchanged staging XMP rating")
                block = block[:index] + original_rating + block[index + 1:]
            normalized.update(block)
            offset += len(block)
    S.need(normalized.hexdigest() == expected and digest_file(raw) == actual, "Staging differs beyond the single XMP rating digit")
    return original, {"staged_source_sha256": actual, "copy_difference": "single_xmp_rating_digit_only", "normalized_source_sha256": expected, "rating_byte_offset": position}


def context():
    ready = S.read_committed(R.REPORT)
    staged = S.read_committed(P.DIAG / "final-heldout-reference-staging-readiness.json")
    profiles = S.read_committed(P.DIAG / "final-heldout-profile-staging-readiness.json")
    inventory = S.read_json(R.PRIVATE, expected_sha=ready["local_inventory_sha256"])[0]
    metadata = S.read_json(R.METADATA, expected_sha=ready["local_metadata_sha256"])[0]
    copies = S.read_json(P.OUTPUT / "final-heldout-staging-receipt.json", expected_sha=staged["local_staging_receipt_sha256"])[0]
    sidecars = S.read_json(P.OUTPUT / "final-heldout-profile-staging.json", expected_sha=profiles["local_profile_receipt_sha256"])[0]
    prior = S.read_committed(REPEAT)
    rf = S.read_committed(P.DIAG / "dr100-candidate-reference-verification.json")
    profile = S.read_json(SETTINGS, expected_sha=rf["batch_profile_record_sha256"])[0]
    S.need(len(inventory["rows"]) == len(metadata["rows"]) == 94 and len(copies["rows"]) == len(sidecars["rows"]) == 53, "Reference roster differs")
    return inventory["rows"], {r["case_id"]: r for r in metadata["rows"]}, Path(copies["folder"]), {r["case_id"]: r for r in copies["rows"]}, {r["case_id"]: r for r in sidecars["rows"]}, profile["settings"], prior["icc_sha256"]


def check_tiff(path, item, metadata, icc_sha, source_orientation, source_subsecond):
    initial = path.stat()
    settings, wb = P.read_settings(path), P.read_wb_header(path)
    source = item["source_policy"]["source"]
    checks = {key: settings.get(key) == value for key, value in P.RENDER_SETTINGS.items()}
    checks.update(source_WB=wb["WhiteBalance"] == source["source_wb_mode"], source_Kelvin=wb["ColorTemperature"] == source["source_kelvin"], capture_time=settings.get("DateTimeOriginal") == metadata["metadata"]["exif"]["dateTimeOriginal"])
    with tifffile.TiffFile(path) as tif:
        pg = tif.pages[0]
        orientation = int(pg.tags["Orientation"].value)
        exif = pg.tags["ExifTag"].value
        subsecond = exif.get("SubsecTimeOriginal", exif.get("SubSecTimeOriginal"))
        checks.update(rgb16=pg.shape == (5152, 7728, 3) and pg.dtype.name == "uint16" and pg.photometric.name == "RGB" and pg.planarconfig.name == "CONTIG" and not pg.extrasamples and tuple(pg.tags["BitsPerSample"].value) == (16, 16, 16), orientation=orientation == source_orientation, subsecond=subsecond is not None and str(subsecond) == source_subsecond, icc=sha256(pg.tags[34675].value).hexdigest() == icc_sha, format=pg.compression.name == "NONE" and tif.byteorder == "<" and not pg.is_tiled and pg.predictor == pg.fillorder == pg.sampleformat == 1)
        checks["complete_strip"] = len(pg.dataoffsets) == len(pg.databytecounts) == 1 and 8 <= pg.dataoffsets[0] <= 32 << 20 and pg.databytecounts[0] == 5152 * 7728 * 6 and pg.dataoffsets[0] + pg.databytecounts[0] == initial.st_size
    S.need(all(checks.values()), "TIFF integrity/header check failed: " + str([key for key, passed in checks.items() if not passed]))
    digest = digest_file(path)
    final = path.stat()
    S.need((initial.st_size, initial.st_mtime_ns, initial.st_ino) == (final.st_size, final.st_mtime_ns, final.st_ino), "Reference changed during verification")
    return {"sha256": digest, "source_sha256": item["source_sha256"], "bytes": final.st_size, "source_orientation": source_orientation, "orientation": orientation, "checks": checks}


def copy_exclusive(source, destination, digest):
    if not destination.exists():
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix="reference-stage-", delete=False) as outgoing:
            staging = Path(outgoing.name)
            with source.open("rb") as incoming:
                shutil.copyfileobj(incoming, outgoing, 4 << 20)
        S.need(digest_file(staging) == digest and not destination.exists(), "Staging copy differs or destination appeared")
        staging.rename(destination)
    S.need(digest_file(destination) == digest and digest_file(source) == digest, "Reference copy differs")


def publish_once(path, value):
    if path.exists():
        S.need(P.read(path) == value, "Existing reference receipt differs")
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="reference-receipt-", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    S.need(not path.exists(), "Reference receipt appeared concurrently")
    temporary.rename(path)


def check_all(install, only_new=False):
    S.need(not (install and only_new), "Full reference set required for installation")
    rows, metadata, stage, copies, profiles, profile_settings, icc_sha = context()
    qualified, missing, failed = [], 0, 0
    counts = {"P": 0, "W": 0}
    for item in rows:
        case = item["case_id"]
        if only_new and item["target"]["present"]:
            continue
        try:
            if item["target"]["present"]:
                path = P.ROOT / item["target"]["file"]
                orientation, subsecond = verify_source_header(Path(item["source_path"]), item, metadata[case])
                result = check_tiff(path, item, metadata[case], icc_sha, orientation, subsecond)
                S.need(result["sha256"] == item["target"]["sha256"], "Existing target bytes changed")
                origin = "existing_frozen_reference"
            else:
                copy, profile = copies[case], profiles[case]
                name = item["name"]
                S.need(copy["name"] == profile["name"] == name and copy["source_sha256"] == item["source_sha256"], "Staging receipt differs")
                raw, base = stage / name, stage / Path(name).stem
                candidates = [p for p in stage.glob(base.name + ".*") if p.suffix.lower() in (".tif", ".tiff")]
                if not candidates or not base.with_suffix(".FP4").is_file():
                    missing += 1
                    continue
                S.need(len(candidates) == 1, "Staged TIFF candidates differ")
                source_for_header, staging_proof = verify_staged_source(raw, item, metadata[case])
                orientation, subsecond = verify_source_header(source_for_header, item, metadata[case])
                path = candidates[0]
                fp4 = base.with_suffix(".FP4")
                profile_sha = verify_output_profile(fp4, name, profile_settings)
                result = check_tiff(path, item, metadata[case], icc_sha, orientation, subsecond)
                result["staging_source_proof"] = staging_proof
                result["output_profile_sha256"] = profile_sha
                result["input_profile_sha256_at_staging"] = profile["profile_sha256"]
                origin = "new_camera_reference"
                if install:
                    dest = DEST / case
                    dest.mkdir(parents=True, exist_ok=True)
                    copy_exclusive(path, dest / "reference.tif", result["sha256"])
                    copy_exclusive(fp4, dest / "reference.FP4", profile_sha)
                    path = dest / "reference.tif"
                counts[item["source_policy"]["kind"]] += 1
                print("NEW_REFERENCE_VERIFIED", case, item["source_policy"]["kind"], flush=True)
            qualified.append({"case_id": case, "kind": item["source_policy"]["kind"], "file": str(path), "origin": origin, **result})
        except (ValueError, OSError, KeyError, IndexError, ET.ParseError) as exc:
            failed += 1
            print("REFERENCE_HOLD", case, type(exc).__name__, str(exc).split(":")[0], flush=True)
    print("REFERENCE_COUNTS", len(qualified), "new", counts, "missing", missing, "failed", failed, flush=True)
    if install and len(qualified) == 94 and not missing and not failed:
        publish_once(PRIVATE, {"schema": "final-heldout-qualified-references-v1", "readiness_sha256": S.sha(R.REPORT), "inventory_sha256": S.sha(R.PRIVATE), "rows": qualified})
        rating_only = sum(r.get("staging_source_proof", {}).get("copy_difference") == "single_xmp_rating_digit_only" for r in qualified)
        publish_once(PUBLIC, {"schema": "final-heldout-reference-verification-v1", "verified": True, "local_manifest_sha256": S.sha(PRIVATE), "readiness_sha256": S.sha(R.REPORT), "inventory_sha256": S.sha(R.PRIVATE), "reference_count": 94, "existing_verified": 41, "new_verified": 53, "new_policy_counts": counts, "staging_rating_only_differences_verified": rating_only, "reference_settings": P.RENDER_SETTINGS, "scope": "All 94 acquisition TIFFs, exact existing hashes or new camera output profile and source identities, complete 16-bit RGB strips, sRGB profile, RAW/TIFF orientation and capture subsecond metadata. A staging copy may differ solely in one bounded XMP star-rating digit, proved by exact whole-file normalized SHA-256 against the immutable original. Working-grid alignment is checked at pair preparation."})
    return 1 if failed else 2 if install and missing else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Copy qualified camera references to private evaluation paths")
    parser.add_argument("--new-only", action="store_true", help="Verify available new camera outputs without rehashing the 41 existing references")
    args = parser.parse_args()
    raise SystemExit(check_all(args.install, args.new_only))
