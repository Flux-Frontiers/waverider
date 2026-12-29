# Release Notes -- v0.17.1

> Released: 2026-12-29

A maintenance release. The code and the package's requirements are the same as
in 0.17.0. What changes is the set of versions the repository develops, tests
and benchmarks with.

## What changed

**The lock closes four security alerts.** httpx2 and httpcore2 move to 2.18.4,
past two high alerts and two medium ones. Both come in through huggingface-hub,
which only the benchmarks use, so a plain `pip install waverider` never had
them. The lock also moves transformers to 5.27.1.

One alert stays open: Pillow has a medium one with no fixed version yet.

## Upgrading

Nothing to do. If you work from a clone, run `poetry install` to get the new
versions.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
