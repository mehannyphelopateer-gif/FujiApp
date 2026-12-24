"""Dry run only. Read pinned metadata and emit aggregate fold commitments to stdout."""
from collections import Counter
from hashlib import sha256
import json

import prepare_dr100_support_study as study
from prepare_dr100_support_study import digest, keyed, need

DESIGN = "02c6ce3bae2246a2aee13861a9a288e987ae4a3fbe89bcc5ad3d31ebc7cca43e"
ALIGNMENT = "09356b8e23c1933bb6313485cffd58eed45786e7f56669f9e72e2511610262e6"


def pinned(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, f"Changed metadata {path.name}")
    return json.loads(raw)


def orders_for(base, rows, support, seed):
    """Filter historical slots before reallocating omissions in the complement."""
    names = {r["name"] for r in rows}
    need(len(names) == len(rows) and len(base) == 20, "Invalid historical roster")
    need(len(set(support)) == len(support) in (0, 9) and names.isdisjoint(support),
         "Partial, duplicate or overlapping support")
    groups = study.strata(rows)
    n = len(support)
    quotas = study.quota(groups, 20 * n)
    omissions = []
    for group, members in groups.items():
        ranked = sorted(members, key=lambda x: (keyed("omit", seed, x), x))
        omissions.extend(ranked[:quotas[group]])
    omissions.sort(key=lambda x: (keyed("epoch", seed, x), x))
    orders = []
    for i, epoch in enumerate(base):
        order = [x for x in epoch if x in names]
        need(len(order) == len(names) and set(order) == names, "Bad parent epoch")
        omit = set(omissions[i*n:(i+1)*n])
        slots = [j for j, x in enumerate(order) if x in omit]
        ranked = sorted(support, key=lambda x: (keyed("candidate-order", seed, i+1, x), x))
        for j, x in zip(slots, ranked, strict=True):
            order[j] = x
        need(len(set(order)) == len(names) and set(order) == (names - omit) | set(support),
             "Bad fold epoch")
        orders.append(order)
    visits = Counter(x for epoch in orders for x in epoch)
    need(all(visits[x] in (19, 20) for x in names) and all(visits[x] == 20 for x in support),
         "Bad fold coverage")
    return orders


def profile_check(report, session):
    family = "4080/6600"
    full = report["profiles"]["profiles"][family]
    other_sessions = set(full["fit_sessions"]) - {session}
    profiles = [x["profiles"]["profiles"][family] for x in report["kelvin6600_fit_LOSO"]
                if x["held_session"] == session] if session in full["fit_sessions"] else [full]
    need(bool(profiles), "Missing fold profile")
    for p in profiles:
        ratios = p["target_ratios"]
        need(p["status"] == "candidate" and p["fit_scenes"] >= 3
             and set(p["fit_sessions"]) == other_sessions and len(other_sessions) >= 2
             and p["source_shifts_observed"] == [[20, -60]]
             and ratios == full["target_ratios"]
             and [(ratios[k]["num"], ratios[k]["den"]) for k in ("R/G", "B/G")]
             == [(310, 151), (455, 302)], "Fold calibration differs")
    return sorted(other_sessions)


def build():
    parent = pinned(study.PARENT, study.PARENT_SHA)
    design = pinned(study.PLAN, DESIGN)
    alignment = pinned(study.DIAG / "wb-alignment-report.json", ALIGNMENT)
    fit = [x for x in parent["scenes"] if x["role"] == "fit"]
    candidates = design["candidates"]
    support = [x["name"] for x in candidates]
    need(len(fit) == 455 and len(support) == 9 and all(
        x["neutral_kind"] == "G" and x["resolved_capture_dr"] == 100 for x in candidates),
        "Changed scope")
    pool = {x["name"] for x in fit} | set(support)
    dev = [x for x in parent["scenes"] if x["role"] == "development"]
    sessions = sorted({x["session"] for x in fit})
    need(len(pool) == 464 and len(dev) == 116 and len(sessions) == 8 and
         all(x["session"] not in sessions and x["name"] not in pool for x in dev),
         "Development overlap or roster change")
    shifts = Counter()
    for row in fit:
        policy = alignment["policies"][row["name"]]
        if row["neutral_kind"] == "W":
            r, b = policy["source_shift"]
            need(policy["source_mode"] == 0 and r % 20 == b % 20 == 0, "Auto metadata mismatch")
            shifts[(row["captureDynamicRange"], r // 20, b // 20, row["session"])] += 1
    replay = {}
    for seed in study.SEEDS:
        base = parent["orders"][str(seed)]
        orders = orders_for(base, fit, support, seed)
        need(orders == study.reconstruct_orders(design, parent, seed), "Full schedule mismatch")
        replay[str(seed)] = digest(orders)
    folds, covered = [], Counter()
    for session in [*sessions, "support"]:
        keep = [x for x in fit if x["session"] != session]
        held = candidates if session == "support" else [x for x in fit if x["session"] == session]
        test = {x["name"] for x in held}
        covered.update(test)
        kinds = {x["neutral_kind"] for x in held}
        need(kinds == {"G"} or bool(kinds) and kinds <= {"W", "P"}, "Mixed or unknown route")
        commitments = {}
        for seed in study.SEEDS:
            base = parent["orders"][str(seed)]
            orders = orders_for(base, keep, [] if session == "support" else support, seed)
            need(set().union(*orders) == pool - test, "Wrong training complement")
            if session == "support":
                need(orders == base, "Support exclusion changed parent order")
            commitments[str(seed)] = digest(orders)
        counts = Counter(f'{x.get("captureDynamicRange", x.get("resolved_capture_dr"))}/{x["neutral_kind"]}'
                         for x in held)
        folds.append(dict(session=session, route="G" if kinds == {"G"} else "neutral",
                          held=len(test), counts=dict(sorted(counts.items())),
                          profile_sessions=profile_check(alignment, session),
                          slots_per_epoch=len(keep), updates=sum(map(len, orders)), order_sha256=commitments))
    need(covered == Counter(pool), "Incomplete or repeated test coverage")
    return dict(status="metadata rehearsal only; fresh holdout missing", parent=study.PARENT_SHA,
                design=DESIGN, alignment=ALIGNMENT, full_replays=replay, selected_seed=None,
                normal_auto=[dict(dr=dr, red=r, blue=b, session=session, count=count)
                             for (dr, r, b, session), count in sorted(shifts.items())],
                scenes=len(covered), updates_per_seed=sum(x["updates"] for x in folds), folds=folds)


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
