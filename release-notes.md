# Release Notes -- v0.17.0

> Released: 2026-12-10

`graph_from_disulfides` now gives every disulfide its own node. Bonds that
differ only by chain used to share one, so some were lost. This changes how you
look up a bond. The geometry and the visualizations do not change.

## What changed

**Chains are part of a bond's key.** The graph named a bond by its PDB id and
residue numbers, so the same bond in two chains of a structure was one node. In
proteusPy's full database, 8,701 of 175,277 bonds had no node of their own. The
key is now proteusPy's database id, such as `2q7q_75D_140D`.

**Dependencies are current.** The turtlend floor is now 0.1.2. The lock moves
filelock, soupsieve and tornado past every open Dependabot alert.

**WaveRider has a logo.** The README now opens with its banner.

## Upgrading

Run `pip install -U waverider`. Code that looks up a disulfide by the old key,
such as `1egs_24_84`, must add the chains: `1egs_24A_84A`.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
