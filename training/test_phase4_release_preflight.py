"""Metadata-only tests for the prospective release rehearsal."""
import json
import unittest

import phase4_release_preflight as release


class Rehearsal(unittest.TestCase):
    def test_replay(self):
        result = release.build()
        self.assertEqual(result, json.loads((release.study.DIAG / "phase4-release-preflight.json").read_text()))
        self.assertEqual((result["scenes"], result["updates_per_seed"]), (464, 72800))
        self.assertEqual([f["held"] for f in result["folds"]], [3, 3, 5, 48, 122, 127, 146, 1, 9])
        self.assertEqual([f["route"] for f in result["folds"]], ["neutral"] * 7 + ["G"] * 2)
        for fold in result["folds"]:
            self.assertEqual(set(fold["order_sha256"]), {"42", "43", "44"})
            self.assertNotIn(fold["session"], fold["profile_sessions"])

    def test_invalid_support(self):
        names = list(range(200))
        rows = [dict(name=i, captureDynamicRange=400, neutral_kind="W") for i in names]
        for support in [[200]*9, list(range(8)), list(range(199, 208))]:
            with self.assertRaisesRegex(ValueError, "overlapping support"):
                release.orders_for([names]*20, rows, support, 42)

    def test_bad_epoch(self):
        rows = [dict(name=i, captureDynamicRange=400, neutral_kind="W") for i in range(2)]
        for bad in [[0, 0], [1]]:
            with self.assertRaisesRegex(ValueError, "parent epoch"):
                release.orders_for([[0, 1]]*19 + [bad], rows, [], 42)

    def test_profile_contamination(self):
        for key, value in [("fit_sessions", [3, 8, 11]), ("fit_scenes", 2),
                           ("source_shifts_observed", [[20, 60]]), ("target_ratios", {})]:
            report = release.pinned(release.study.DIAG / "wb-alignment-report.json", release.ALIGNMENT)
            fold = report["kelvin6600_fit_LOSO"][0]
            fold["profiles"]["profiles"]["4080/6600"][key] = value
            with self.assertRaisesRegex(ValueError, "calibration differs"):
                release.profile_check(report, fold["held_session"])
