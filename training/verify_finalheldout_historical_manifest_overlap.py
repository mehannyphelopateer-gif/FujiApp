"""Audit older Phase 2/3 roster identity overlap without reading scores or pixels."""

from collections import Counter
from hashlib import file_digest
from pathlib import Path
import re

import prepare_dr100_independent_validation as P
import prepare_dr100_support_study as S
import prepare_finalheldout_routing_readiness as R


CODE = Path(__file__).resolve()
PUBLIC = P.DIAG / "final-heldout-historical-roster-overlap.json"
PRIVATE = P.OUTPUT / "final-heldout-historical-roster-overlap.json"
MANIFESTS = {"Phase 3": "phase3-corpus-manifest.json", "Phase 2": "phase2-held-out-manifest.json"}


def verify():
    readiness = S.read_committed(R.REPORT)
    inventory = S.read_json(R.PRIVATE, expected_sha=readiness["local_inventory_sha256"])[0]
    by_identity = {(r["shoot"], r["name"]): r for r in inventory["rows"] if r["shoot"] is not None}
    S.need(len(inventory["rows"]) == 94 and len(by_identity) == 59, "Current historical alias coverage differs")
    bindings = {S.relative(CODE): S.sha(CODE), S.relative(R.REPORT): S.sha(R.REPORT)}
    hashes, counts, rows = {}, {}, []
    for phase, name in MANIFESTS.items():
        path = P.CAL / name
        old, digest = S.read_json(path)
        bindings[S.relative(path)] = digest
        counts[phase] = {}
        for role, roster in old.items():
            S.need(isinstance(roster, list), "Unexpected historical roster structure")
            found = Counter()
            for item in roster:
                key = (item["shoot"], item["fileName"])
                if key not in by_identity:
                    continue
                shoot, filename = key
                current = by_identity[key]
                S.need(re.fullmatch(r"Shoot \d+", shoot) and re.fullmatch(r"DSCF\d{4}\.RAF", filename), "Historical identity path differs")
                alias = P.CAL / shoot / filename
                if key not in hashes:
                    with alias.open("rb") as stream:
                        hashes[key] = file_digest(stream, "sha256").hexdigest()
                S.need(hashes[key] == current["source_sha256"], "Historical alias differs from exact reserved source")
                found["manifest_matches"] += 1
                found["exact_source_hash_matches"] += 1
                rows.append({"phase": phase, "historical_role": role, "case_id": current["case_id"], "source_sha256": current["source_sha256"]})
            counts[phase][role] = {key: found[key] for key in ("manifest_matches", "exact_source_hash_matches")}
        S.need(S.sha(path) == digest, "Historical roster changed during audit")
    by_phase = {phase: {r["case_id"] for r in rows if r["phase"] == phase} for phase in MANIFESTS}
    S.write_once(PRIVATE, {"schema": "final-heldout-historical-roster-overlap-private-v1", "local_current_inventory_sha256": S.sha(R.PRIVATE), "rows": rows})
    S.write_once(PUBLIC, {"schema": "final-heldout-historical-roster-overlap-v1", "verified": True, "bindings": bindings, "local_details_sha256": S.sha(PRIVATE), "current_reserved_sources": 94, "current_assigned_historical_shoots": 59, "historical_roster_matches": counts, "distinct_sources_matching_either_phase": len(set.union(*by_phase.values())), "distinct_sources_matching_both_phases": len(set.intersection(*by_phase.values())), "scope": "Exact historical manifest membership and RAW alias SHA identity only. No older individual scores, pixels or model evaluations were read. Membership in earlier project rosters limits first-ever independence, while the current approved/candidate source clearance and frozen current model comparisons remain separately valid."})
    print("FINAL_HELDOUT_HISTORICAL_ROSTER_OVERLAP", S.sha(PUBLIC), flush=True)


if __name__ == "__main__":
    verify()
