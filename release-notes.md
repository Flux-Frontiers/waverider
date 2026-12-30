# Release Notes -- v0.17.2

> Released: 2026-12-29

WaveRider now works with numpy 2, which the security fix for pyarrow needs.

## What changed

**numpy 2 is allowed.** The requirement was `numpy>=1.26,<2` and is now
`numpy>=1.26,<3`. All 365 tests pass on numpy 2.2.6. The code does not change.

**pyarrow 26.0.1 in the lock.** Earlier versions carry a Brotli decoder with a
critical flaw (CVE-2026-111497). The fixed version needs numpy 2, so the old
limit kept it from working beside WaveRider. proteusPy, in the `bench` extra,
brings pyarrow in.

**A smaller setup for working on the viewer.** The `viz` dependency group no
longer installs Jupyter, which nothing here used. That removes 76 packages,
among them bleach, which has an open security alert and no fixed version. The
viewer works as before.

## Upgrading

Upgrade with `pip install -U waverider`. If you use the `bench` extra, also run
`pip install -U pyarrow numpy`.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
