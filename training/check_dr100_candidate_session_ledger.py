"""Compare normalized capture times for the nine DR100 candidates and approved pool.

The optional input is an independently sourced, metadata-only ledger for these
two allowlists. This checker has no protected-data input and cannot grant release.
"""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "training/diagnostics"
CANDIDATES = DIAG / "dr100-candidate-input-manifest.json"
APPROVED = DIAG / "matched-gamma-training-manifest-v2.json"
LEDGER = ROOT / "training/coordination/.local/dr100-approved-583-capture-ledger.json"
CANDIDATES_SHA = "9630f7acc06e26d8fa7fef7bdef1c469ce2c617af17103559aebd198cd0685df"
APPROVED_SHA = "ff0fad18b4fd6ca9e8ca36e728e526b95bf975b6dd07f88da844db50089e62b2"
SCHEMA = "dr100-approved-583-capture-ledger-v1"
GAP_SECONDS = 3 * 3600
STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path, expected=None, max_bytes=None):
    need(path.is_file() and path.resolve(strict=True) == path, f"Invalid file: {path.name}")
    if max_bytes is not None:
        need(path.stat().st_size <= max_bytes, "Metadata ledger exceeds its byte limit")
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    need(expected is None or digest == expected, f"Changed scope: {path.name}")
    return json.loads(data), digest


def timestamp(value):
    need(isinstance(value, str) and STAMP.fullmatch(value), "Timestamp requires ISO 8601 seconds and an explicit offset")
    need(not value.endswith("-00:00"), "Unknown local offset is not a verified time base")
    if not value.endswith("Z"):
        need(int(value[-5:-3]) <= 23 and int(value[-2:]) <= 59, "Invalid UTC offset")
    local = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return local, local.astimezone(timezone.utc)


def validate_rows(rows, expected, exact_capture=None):
    need(isinstance(rows, list) and len(rows) == len(expected), "Capture ledger coverage differs from scope")
    actual = {}
    for row in rows:
        need(isinstance(row, dict) and set(row) == {"name", "raf_sha256", "capture_time"},
             "Unexpected capture ledger fields")
        name = row["name"]
        need(name in expected and name not in actual and row["raf_sha256"] == expected[name],
             "Ledger source differs from the bound manifest")
        local, actual[name] = timestamp(row["capture_time"])
        if exact_capture is not None:
            need(local.strftime("%Y:%m:%d %H:%M:%S") == exact_capture[name], "Candidate wall-clock timestamp differs")
    return actual


def minimum_gap_seconds(candidate_times, pool_times):
    return int(min(abs((a - b).total_seconds()) for a in candidate_times for b in pool_times))


def calculate():
    candidates, _ = read_json(CANDIDATES, CANDIDATES_SHA)
    approved, _ = read_json(APPROVED, APPROVED_SHA)
    rows = candidates["scenes"]
    pool = approved["scenes"]
    need(candidates["training_admission"] is False and len(rows) == 9, "Candidate scope differs")
    need(len(pool) == 583 and {row["role"] for row in pool} == {"fit", "development"}, "Approved scope differs")
    candidate_ids = {r["name"]: r["raf_sha256"] for r in rows}
    pool_ids = {r["name"]: r["inputs"]["linear"]["source_raf_sha256"] for r in pool}
    need(len(candidate_ids) == 9 and len(pool_ids) == 583, "Duplicate source names")
    need(len(set(candidate_ids.values())) == 9 and len(set(pool_ids.values())) == 583, "Duplicate source hashes")
    need(not set(candidate_ids.values()) & set(pool_ids.values()), "Candidate/approved RAW identity collision")
    report = {
        "candidate_manifest_sha256": CANDIDATES_SHA, "approved_manifest_sha256": APPROVED_SHA,
        "approved_source_sha256_disjoint": True, "gap_rule_seconds": GAP_SECONDS,
        "session_overlap": "unverified", "protected_scope": "unverified",
        "qualification_status": "held", "training_admission": False,
    }
    if not LEDGER.exists() and not LEDGER.is_symlink():
        return {**report, "reason": "Approved capture-time ledger absent."}
    ledger, digest = read_json(LEDGER, max_bytes=256 << 10)
    need(set(ledger) == {"schema", "candidate_manifest_sha256", "approved_manifest_sha256", "source_metadata_receipt_sha256",
                         "time_base_verified", "candidate_rows", "approved_rows"}, "Unexpected ledger schema fields")
    need(ledger["schema"] == SCHEMA and ledger["candidate_manifest_sha256"] == CANDIDATES_SHA
         and ledger["approved_manifest_sha256"] == APPROVED_SHA, "Ledger scope differs")
    need(ledger["time_base_verified"] is True and re.fullmatch(r"[0-9a-f]{64}", ledger["source_metadata_receipt_sha256"]),
         "Independent metadata provenance or compatible time base is missing")
    original = {r["name"]: r["dateTimeOriginal"] for r in rows}
    candidate_times = validate_rows(ledger["candidate_rows"], candidate_ids, original)
    pool_times = validate_rows(ledger["approved_rows"], pool_ids)
    mins = {role: minimum_gap_seconds(candidate_times.values(), [pool_times[r["name"]] for r in pool if r["role"] == role])
            for role in ("fit", "development")}
    return {**report, "ledger_sha256": digest, "source_metadata_receipt_sha256": ledger["source_metadata_receipt_sha256"],
            "session_overlap": "overlap" if min(mins.values()) <= GAP_SECONDS else "disjoint",
            "minimum_capture_gap_seconds_by_existing_role": mins,
            "limits": "Computed from the supplied normalized ledger. Authenticity of its underlying timestamp evidence is independent."}


if __name__ == "__main__":
    try:
        print(json.dumps(calculate(), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Session clearance held: {exc}")
