# DR100 clearance follow-up

## Approved-pool timing

The November 13 GitHub publication identifies all 583 approved sources by name. The November 14 pre-shoot plan was published 15 hours, 5 minutes and 43 seconds later and records that the shoot was pending. The corresponding project conversation shows approval of the plan shortly before publication.

The original project conversation confirms transfer of all 18 first-attempt RAFs on November 16. The GitHub report published about 54 seconds later records an 18-file filename range that contains all nine current candidate names. This corroborates the connection between the transfer and the candidate batch. It dates the transfer and publication, while the actual capture start still rests on the pre-shoot status and camera metadata.

The nine candidate hashes are disjoint from the 583 approved hashes. The closest gap in the offset-bearing EXIF records is 98 hours, 47 minutes and 26 seconds. The formal checker still returns `session_overlap: unverified`. Clearance requires a conservative cross-pool clock error bound below 95 hours, 47 minutes and 26 seconds, or independently dated bounds tied to the actual approved and candidate captures that establish a gap strictly greater than three hours. The existing formal ledger path remains empty pending that evidence.

Evidence and scope are recorded in the [publication timing receipt](../diagnostics/dr100-candidate-capture-publication-timing.json), the [alignment and clearance receipt](../diagnostics/dr100-candidate-reference-alignment-and-clearance.json), and the [candidate manifest](../diagnostics/dr100-candidate-input-manifest.json).

## Protected-scope custodian attestation

**Status:** Awaiting completed verification by the custodian. The exact candidate manifest SHA-256 is `9630f7acc06e26d8fa7fef7bdef1c469ce2c617af17103559aebd198cd0685df`.

The custodian can return the following summary after checking that manifest against the protected scope they manage.

```text
Custodian name and capacity:
Verification date and receipt identifier:
Candidate manifest SHA-256:
Opaque protected scope version:
Source SHA-256 separation, including known aliases [pass/fail/unverified]:
Minimum capture gap strictly greater than three hours [pass/fail/unverified]:
Identity and time coverage complete [yes/no]:
Time-base verification method or receipt identifier:
```

Protected filenames, paths, hashes, timestamps, counts and media stay with the custodian. Incomplete source coverage leaves the affected result unverified. Missing or incomparable capture times leave the time result unverified.
