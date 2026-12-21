"""Data adapter for the prepared, budget-matched DR100 follow-up.

Candidate preflight reads only the nine derived pair files. Historical pair
access is lazy and delegates to the original study's validated data loader.
There is no optimizer or model execution entrypoint here.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import cache_dr100_support_study_pairs as C
import prepare_dr100_support_study as S


class PreparedStudy:
    def __init__(self, design_sha, readiness_sha):
        self.design_sha = design_sha
        self.readiness_sha = readiness_sha
        self.plan = S.load_plan(design_sha)
        S.need(S.sha(S.RECEIPT) == readiness_sha, "Pair readiness SHA differs")
        self.receipt = C.verify(self.plan, design_sha)
        self.parent = S.read_committed(S.PARENT, S.PARENT_SHA)
        self.candidates = {row["name"]: row for row in self.plan["candidates"]}
        self.cache = {row["name"]: row for row in self.receipt["rows"]}
        self.historical_names = {role: {row["name"] for row in self.parent["scenes"] if row["role"] == role}
                                 for role in ("fit", "development")}
        self._historical_loaders = {}
        self._validated_parent = None
        S.need(set(self.candidates) == set(self.cache) == set(S.NAMES)
               and not (set(self.candidates) & (self.historical_names["fit"] | self.historical_names["development"])),
               "Study source roster differs")

    def orders(self, seed):
        return S.reconstruct_orders(self.plan, self.parent, seed)

    def candidate_pair(self, name, arm):
        S.need(arm in S.ARMS and name in self.candidates, "Candidate outside prepared pair scope")
        candidate, row = self.candidates[name], self.cache[name]
        S.need(candidate["source_sha256"] == row["source_sha256"] and candidate["neutral_kind"] == "G"
               and candidate["resolved_capture_dr"] == 100, "Candidate source provenance differs")
        width, height = self.plan["geometry"]["candidate_working_wh"]
        arrays = []
        for key, working_key in (("input", "aligned_input_working_sha256"), ("target", "target_working_sha256")):
            spec = row[key]
            path = S.ROOT / spec["file"]
            S.need(path == S.CACHE / Path(name).stem / f"{key}.npy", "Prepared pair path escaped scope")
            S.checked(path, spec["sha256"])
            array = np.load(path, allow_pickle=False)
            S.need(array.dtype == np.float32 and array.shape == (height, width, 3) and np.isfinite(array).all()
                   and S.fingerprint(array) == spec["working_sha256"] == candidate[working_key], "Prepared pair pixels differ")
            S.checked(path, spec["sha256"])
            arrays.append(array)
        x, y = arrays
        S.need(0 <= x.min() <= x.max() <= 1, "Candidate input outside unit range")
        # Identical tensor convention and conditioning formula to the original study.
        tensor = lambda value: torch.from_numpy(np.ascontiguousarray(value.transpose(2, 0, 1))).unsqueeze(0)
        condition = torch.tensor([np.log2(candidate["resolved_capture_dr"] / 100) / 2], dtype=torch.float32)
        return tensor(x), tensor(y), condition

    def get(self, name, arm, role):
        S.need(arm in S.ARMS and role in self.historical_names, "Unknown study arm or role")
        if name in self.candidates:
            S.need(role == "fit", "Candidate unavailable to development")
            return self.candidate_pair(name, arm)
        S.need(name in self.historical_names[role], "Source outside frozen historical role")
        # Only a future authorized caller requesting a historical pair invokes
        # the original full manifest validation and the original pixel loader.
        import neutral_wb_study_data as D
        if self._validated_parent is None:
            self._validated_parent = D.load_manifest(S.PARENT_SHA)
        key = (arm, role)
        if key not in self._historical_loaders:
            self._historical_loaders[key] = D.Pairs(self._validated_parent, arm, role=role)
        return self._historical_loaders[key].get(name)


def candidate_preflight(study):
    for name in S.NAMES:
        control = study.get(name, "G", "fit")
        neutral = study.get(name, "neutral", "fit")
        S.need(all(torch.equal(a, b) for a, b in zip(control, neutral, strict=True))
               and control[2].shape == (1,) and control[2].item() == 0.0, "Candidate arm mismatch")
        try:
            study.get(name, "G", "development")
        except ValueError:
            pass
        else:
            raise ValueError("Candidate escaped into development")
    for seed in S.SEEDS:
        orders = study.orders(seed)
        for order in orders:
            S.need(set(order) <= study.historical_names["fit"] | set(study.candidates), "Non-study source in schedule")
    S.need(study._validated_parent is None, "Unexpected historical data validation during candidate preflight")
    return {"candidate_pairs": len(S.NAMES), "identity_tensors_both_arms": len(S.NAMES),
            "candidate_development_refusals": len(S.NAMES), "schedules_reconstructed": len(S.SEEDS),
            "historical_pairs_opened": 0, "model_access": False, "optimizer_updates": 0}


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design-sha", required=True)
    parser.add_argument("--readiness-sha", required=True)
    args = parser.parse_args()
    study = PreparedStudy(args.design_sha, args.readiness_sha)
    print(json.dumps(candidate_preflight(study), indent=2), flush=True)
