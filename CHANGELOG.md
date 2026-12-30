# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- `.mcp.json.template` and `scripts/setup-mcp.sh`. The Claude Code plugins start
  the PyCodeKG and DocKG servers.

### Fixed

- The manifold observer guide describes `DisulfideTree` as proteusPy has built
  it since 0.102.0: binary > quadrant > octant, without a sextant level.

## [0.17.2] - 2026-12-29

### Security

- **pyarrow 26.0.1** in the lock, for CVE-2026-111497 (critical), a flaw in
  the Brotli decoder it carries, fixed in 26.0.1. proteusPy and Streamlit
  bring it in, for the benchmarks and the viewer.

### Changed

- **numpy 2 is allowed.** The requirement goes from `numpy>=1.26,<2` to
  `numpy>=1.26,<3`, and the lock moves from 1.26.4 to 2.2.6. The fixed
  pyarrow needs numpy 2, so the `bench` extra could not use it before.
- The lock carries quiltwright 0.17.1.

### Removed

- PyVista's `jupyter` extra from the `viz` group. Nothing here uses it, and it
  brought in 76 packages, among them bleach, which has an open alert
  (GHSA-g75f-g53v-794x) and no fixed version.

## [0.17.1] - 2026-12-29

### Changed

- **Lock on transformers 5.27.1**, for the benchmarks. No code changes, and
  the package's own requirements are the same.

### Security

- **Lock patched for 4 Dependabot alerts:** httpx2 2.18.4 (3, 1 high) and
  httpcore2 2.18.4 (1 high), both through huggingface-hub in the benchmarks
  group.

## [0.17.0] - 2026-12-10

### Added

- **An Art Techno logo.** The manifold: a lattice of vias for the ambient
  space and one true arc through it where the data lies, a die at its
  middle, with the tagline WIDTH FROM GEOMETRY. `scripts/build_logo.py`
  draws the mark, a 64 px icon and a banner as SVG under `assets/` and
  writes the PNGs. The README shows the banner at the top, by absolute raw
  URL so PyPI shows it too. No code changes.

### Fixed

- **`graph_from_disulfides` keeps bonds that differ only by chain.** It named
  a bond by its PDB id and residue numbers, so 8,701 of proteusPy's 175,277
  bonds had no node of their own. The key now carries the chains, as in
  `2q7q_75D_140D`, and matches proteusPy's database id.

### Changed

- **Fleet packages current.** The `turtlend` floor goes from `>=0.1.1` to
  `>=0.1.2`. The lock moves turtlend to 0.1.2 and proteuspy, for the `bench`
  extra, from 0.100.6 to 0.103.0.

### Security

- **Lock patched for 35 Dependabot alerts:** filelock 4.5.0 (30), soupsieve
  4.1.4 (4, 2 high) and tornado 6.6.2 (1).

## [0.16.3] - 2026-11-02

### Security

- **quiltwright 0.17.0 is the floor**, the first quiltwright release that
  floors Pillow at 13.0.0, so a fresh install cannot pull Pillow 12.3.0 and
  its 41 advisories in through it. The lock moves quiltwright to 0.17.0.
- **Three lock refreshes** clear every open Dependabot alert: #30 (anyio,
  fsspec, gitpython, keras, multidict, tornado, virtualenv and more), #31
  (aiohttp 3.14.5, a dev-only dependency) and #32 (Pillow 13.0.0, Streamlit
  1.66.1, certifi, filelock, msgpack, nbconvert, setuptools, tornado 6.6).

## [0.16.2] - 2026-10-06

### Fixed

- **`waverider-voxel-viz --hld --still` now writes a PNG in manifold mode.**
  The flag was honored by the CT and TVB demos but ignored by the manifold
  path, which always rendered the turntable video. `render_hld_single()`
  takes `still=` and the CLI passes it through. Two tests pin the still path
  on the function and on the dispatch.

### Changed

- **`proteuspy` floor raised to 0.100.6** in the `bench` extra, the current
  release. The lock moves with it, and `poetry lock` also took `urllib3`
  2.7.0 to 2.8.0 as a transitive bump. 361 tests pass.

## [0.16.1] - 2026-10-05

### Changed

- **Fleet floors raised to the current releases:** `turtlend` 0.1.0 -> 0.1.1,
  `quiltwright` 0.15.0 -> 0.16.0, and `proteuspy` (the `bench` extra)
  0.100.3 -> 0.100.5. The lock moves with them. 359 tests pass.

## [0.16.0] - 2026-09-21

### Changed

- **`TurtleND`, `Turtle3D` and `Vector3D` now come from the `turtlend`
  package** ([PyPI](https://pypi.org/project/turtlend/), BSD-3-Clause, NumPy
  only). This repo and proteusPy each carried an identical copy of
  `turtleND.py`, `turtle3D.py` and `vector3D.py`; `turtlend` 0.1.0 is now the
  single source. The three modules here are re-exports, so
  `waverider.turtleND`, `waverider.turtle3D`, `waverider.vector3D` and
  `waverider.TurtleND` keep resolving and no caller changes. `turtlend>=0.1.0`
  is a new main dependency. Verified before and after: 359 tests pass, and a
  `ManifoldObserver` field over 80 points plus a 300-step `TurtleND` walk are
  identical to eight decimal places.

  The `ty` override that silenced five rules for `turtle3D.py` is deleted.
  `turtlend` fixed the annotations it was hiding, and `ty` passes without it.

- **Fleet dependency floors raised and relocked** (`kgrag_priv` sweep item 46):
  `doc-kg` to `>=0.27.0`, `pycode-kg` to `>=0.28.0`. The three packages released on 2026-09-20 and put
  every consumer's lock behind them within hours; this is the routine
  currency bump that follows.

- **`quiltwright` floor raised to `>=0.15.0`** (was `>=0.14.1`) and the `ruff`
  floor from `>=0.4.0` to `>=0.15`, inside the existing `<0.16` cap
  (`kgrag_priv` sweep item 49, tier 1). Nothing here depends on 0.15.0's
  toe-in geometry specifically; this is a currency bump.

- **`doc-kg` and `pycode-kg` are no longer dependencies, and the `kg` extra
  is renamed `bench`** (`kgrag_priv` sweep item 50, #25). Nothing under `src/`
  imports either tool; they build this repo's own indices and are installed
  once, globally. The `bench` extra keeps `proteusPy`, which the canonical
  benchmarks import.

- **Fleet dependencies current.** The `kg` extra floors `doc-kg` 0.22.0 ->
  0.26.0, `pycode-kg` 0.23.1 -> 0.27.1 and `proteuspy` 0.100.1 -> 0.100.3,
  and the lock moves `kgmodule-utils` 0.18.1 -> 0.22.0 to match.

### Removed

- **`CIFAR10_CLAIM_VERIFICATION.md` and `AGENT_BRIEF_CIFAR10_CLAIM.md`** leave
  the public repository. They are internal audit notes, not project
  documentation, and are kept in the private companion repository. The +8.5 pp result they verify is
  unchanged and reproducible from
  `benchmarks/canonical_tests/resnet_manifold_architecture_results.json`.

### Fixed

- **Releases now publish to PyPI.** `release.yml` built the wheel and sdist
  and created the GitHub Release, but had no publish step, so every version on
  PyPI got there by hand and 0.15.0 never did. It now has the fleet's Trusted
  Publishing `publish` job, which uploads the same files the GitHub Release
  carries. A `workflow_dispatch` path takes an existing tag and publishes that
  release's assets, so a release that missed PyPI can be published without
  re-releasing it.

## [0.15.0] - 2026-09-18

### Added

- **`run_e4_scale_test.sh` -- the E4 width sweep, launchable anywhere, aimed at
  the scale hypothesis** (`benchmarks/canonical_tests/run_e4_scale_test.sh`).
  E4 on CIFAR-10 found the empirical optimum at w=59: an exact hit for the
  TwoNN prescription and a 2x undershoot for the shipped k=25 per-class-max
  convention. One exact hit on one dataset is suggestive, not evidence -- but
  it is cheaply testable, and it is the difference between "our prescription
  failed" and "our prescription was measuring the wrong scale". The script runs
  the identical E4 protocol (30 widths x 3 trials x 60 epochs, CPU) on MNIST
  and Fashion-MNIST by default (`nohup ./run_e4_scale_test.sh &` from
  `benchmarks/canonical_tests/`), takes dataset names as arguments, supports
  `E4_QUICK=1` for a smoke test, and logs to `logs/`. Smoke-tested end to end
  on MNIST (quick mode, artifact discarded). The decisive question it answers:
  does w = TwoNN + C - 1 land on the empirical optimum on the two cheap
  datasets as well? Companion change: the three UB manuscripts were reframed
  from optimality to sufficiency claims against E2/E4/E5's verdicts (private
  repo, `1fe0ad4`).

- **`probe-convention` (experiment 5) trained the wrong-width model and would have produced a meaningless result.** The function is supposed to replicate `manifold_dim_probe.py`'s construction under both aggregation conventions: that script trains `ManifoldResNet-d*` at bottleneck width `d_star` (`manifold_dim_probe.py:718`) and defines `n_extra = d_star - k_90` (`:770`). The version that ran first instead built the model at `w_star` and set `n_extra = w_star - k_90` — a different construction that cannot test the published claim, since `w_star = d_star + C - 1` makes `k_90 + (w_star - k_90) == d_star` reduce to `w_star == d_star`, false by pure arithmetic whenever `C > 1`. The "identity fails" output that run produced (`n_extra=18` and `21` against a target of `C-1=9`) was not a measurement of anything and is not reported. Fixed to train at `d_star` and define `n_extra = d_star - k_90`, and the CLI defaults corrected to match that script's actual protocol (`epochs=30, batch_size=256, dropout=0.0`) rather than the inherited `prescription`-sweep defaults (`epochs=60, batch_size=512, dropout=0.3`), which this experiment had never overridden.

- **Experiment 5 ran (corrected), and the dimension-probe identity does not survive the convention its own `w*` is built from** (`benchmarks/canonical_tests/estimator_calibration_probe_convention_cifar10_results.json`, `estimator_calibration_report.md` §5). Under the **global-mean** aggregation the probe was originally published with: `d*=16, k₉₀=7, n_extra=9` — an **exact reproduction** of the committed `manifold_dim_probe_results.json`, from an independent training run with a different script, which is real corroboration the published number isn't a fluke. Under **per-class-max** — the aggregation every `w*` in the ResNet experiments actually comes from — the same protocol on the same dataset gives `d*=19, k₉₀=8, n_extra=11`: **11 ≠ C−1=9**. The identity `k₉₀+n_extra=d*` holds in both rows, but that half is true by construction (`n_extra` is *defined* as `d*-k₉₀`); the one substantive claim, `n_extra=C-1`, is convention-specific — it holds for the aggregation the probe reports its headline number under and fails for the aggregation the rest of the project uses for `w*`, with nothing else changed between the two rows. Answers checklist step 9 against keeping the section's "mechanistic confirmation" framing as-is.

- **Calibration results, and the headline is a negative one: CIFAR-10 has no plateau** (`benchmarks/canonical_tests/estimator_calibration_report.md` and three result JSONs). Run on `tesla`, seeded, every estimator parameter in the artifact.
  - **`profile`** — the local-PCA estimate on CIFAR-10 climbs **4 → 7 → 16 → 29 → 48 → 74** as `k` goes 5 → 200 and never stops climbing. `plateau: null`. **No probed scale gives a stable tangent estimate, so every `d*` in this repo is a function of the `k` it was measured at.** The estimate rises 18× while the median k-NN radius rises 19% (42.4 → 50.3): in 3,072 dimensions the nearest 5 and the nearest 200 neighbours are at nearly the same distance, so `k` is not selecting a scale, it is selecting the sample size the local covariance is estimated from. The run also **reproduces the entire 34/29/19/16 spread in one go** — per-class max 19 at k=25 and 33 at k=50, global mean 16 at k=25 and 28 at k=50 — which until now had to be inferred across three committed artifacts. MLE on the same data: 28.4/28.0/25.9/24.3 at k=3/5/10/20; TwoNN 50.3. Our canonical `d*`=19 sits **below** every MLE reading.
  - **`synthetic`** — the estimator under-reports at every setting, and the shortfall widens with `d` (median `d̂` at τ=0.90, k=200: 4 at true `d`=5, 9 at 10, 17 at 20, 32 at 40). At true `d`=5 and 10 a plateau exists and plateau + τ-correction agrees with an independent MLE to **within a quarter of a dimension** (cube `d`=10: 8.52 vs 8.57). At `d`=20 and 40 there is no plateau on any manifold — the Narayanan–Mitter sample-complexity wall, with 5,000 points unable to certify dimension 20. Two things the handoff did not anticipate: **ambient noise at σ=0.02 destroys every plateau** and inflates MLE 6–15× (swiss roll `d`=5: 4.2 clean → 65.2 noisy), so "no plateau" is what a noisy low-dimensional manifold looks like *as well as* a high-dimensional one and this experiment cannot separate them; and the **torus found a plateau only on its noisy run, at 7.67 for a true `d`=5** — a detected plateau is not self-certifying and should be cross-checked against MLE.
  - **`noise`** — Pope et al. Table 3 replication. MLE(k=3) goes 28.3 → 41.0 → 53.3 → 71.8 → 91.4 → 113.7 → 127.3 as 256…2560 known dimensions are injected, against their 19.7 → 136.1. **The estimator responds to dimension**, monotonically, over a 4.5× range; a flat response would have been serious. Ours starts higher at low injected `d` and converges on their column by 2048, consistent with our `StandardScaler` against their raw pixels.
  - **Experiments 4 and 5 had not run as of this entry.** *(Corrected below: the "no GPU" reading was wrong — these benchmarks run on CPU by design, matching the device every comparison baseline was produced on. Experiment 4 has since run; see the entry below.)*

- **Experiment 4 (`prescription`) ran to completion, and the shipped design rule undershoots the empirical optimum by 2×** (`benchmarks/canonical_tests/estimator_calibration_prescription_cifar10_results.json`, `estimator_calibration_report.md` §4). CIFAR-10, 30 widths, 3 trials, 60 epochs, CPU, ~29 h wall-clock. `optimum_is_broad: false` — the optimum is genuinely sharp, not a flat plateau: only w=48, 57, 59 (of 30 tested) are statistically indistinguishable from the best.
  - **Empirical optimum: w=59, 75.70% ± 1.41%. Shipped prescription (k=25, per-class max): w=28, 69.59% ± 1.09%.** A 6.1-point gap, roughly 5–6σ given w=28's own standard deviation — not noise.
  - **Of 27 estimator settings tested, only 2 land in the optimum band: TwoNN (w=59, exact) and local PCA at k=100/τ=0.9 (w=57).** Every other setting misses, including the manuscript's own convention, every MLE variant (k=3/5/10/20, all prescribing w=33–37), and the global-mean convention (w=25). This is not a coincidence of which two happen to land there: **TwoNN and large-k local PCA are exactly the two estimators the `synthetic` and `profile` experiments above already showed are biased upward.** The optimum isn't validating the design rule; it's landing near where the over-estimating estimators point, while the convention that tries to measure actual local dimension undershoots by nearly 2×.
  - Reading this against the three outcomes named in advance (handoff §4): this is **"sharp optimum, most estimators miss it"** — publishable, but only if the paper says so and names the estimator and the gap.
  - Cost was ~29 h, not the 15–20 h estimated: the largest widths (up to 188K params) cost far more per epoch than the smallest (3K params), a spread that wasn't known when the estimate was made.

- **Estimator provenance travels with every `d*`.** `estimator_params()` builds
  a JSON-serialisable block naming the neighbourhood size `k`, the threshold
  `tau`, the probe budgets, the seed, the aggregation and the preprocessing, and
  every benchmark that writes a results JSON now writes it. The headline
  `d* = 19 -> w* = 28` for CIFAR-10 was previously not reproducible from its own
  artifact: `resnet_manifold_architecture_results.json` recorded `tau` and not
  `k`, and `k` is what separates it from the 34 in
  `cifar10_architecture_results.json`.

- **`--discovery-seed` on every benchmark that measures `d*`, defaulting to 0.**
  Probe-point selection drew from the global NumPy RNG, so `d*` moved by one to
  two between identical runs and no committed `d*` could be reproduced by
  re-running its script.

- **Bootstrap confidence interval on the mean estimate.** Both estimators now
  return `n_probe`, `mean_ci95_low` and `mean_ci95_high` alongside the point
  estimate. Deliberately not offered for the per-class *maximum*: that is an
  order statistic over the probe budget, and the bootstrap of a sample maximum
  is inconsistent.

- **`tests/test_dimensionality_calibration.py`** — the estimator measured
  against manifolds whose intrinsic dimension is known by construction (uniform
  cubes and spheres, rigidly embedded), with a committed bias table as a
  regression guard. It pins three structural facts: the estimate rises
  monotonically with `k`, it rises monotonically with `tau` toward a ceiling
  near `tau * d`, and the per-class maximum drifts upward with the probe budget.
  The previous tests covered only exactly flat, noiseless subspaces, where local
  PCA is trivially exact.

### Changed

- **`DEFAULT_K_PCA = 25` is now the shared `--k-pca` default** across the
  benchmark scripts that prescribe a bottleneck width, replacing per-script
  defaults of 25, 30 and 50. That single inconsistency produced CIFAR-10 reading
  34 in one canonical artifact and 19 in another, which `docs/RESULTS.md`
  attributed to differing preprocessing; both scripts in fact apply the same
  `StandardScaler`, and the difference was `k`. Two scripts deviate on purpose
  and now say so inline: `iris_manifold_architecture.py` (k=10, four features and
  50 points per class) and `clinical/disease_manifold_architecture.py` (k=20).

  **This changes results for scripts previously defaulting to 30 or 50.** Pass
  `--k-pca 50` to reproduce a pre-existing artifact recorded at 50.

- `docs/RESULTS.md` and `README.md` now state one canonical convention — local
  PCA at k=25, tau=0.90, per-class maximum — with the other readings tabulated as
  sensitivity rather than presented as competing measurements of one quantity.
  The README previously gave three different CIFAR-10 `d*` values (34, 19, 16)
  in three sections without saying they were different statistics.

- **`quiltwright` floor raised to `>=0.14.1`** (was `>=0.7.0`), to stay
  current with the fleet's other consumer rather than for anything called
  here directly. This repo's `view_cone` kwarg passes straight through to
  `render_quilt()` and has always meant "use exactly this cone"; the 35-degree
  cap `quiltwright.quilt.resolve_view_cone()` added in 0.14.0 is a separate
  function this repo never calls, so nothing here changes behavior.

### Fixed

- **`estimator_calibration.py` deadlocked on the first `model.fit()`, silently.** It bootstrapped TensorFlow lazily, inside `run_prescription`, after the estimator sweep had already driven Accelerate's BLAS threadpool. Every other canonical benchmark calls `setup_tensorflow()` at **module scope, before importing keras** — `resnet_manifold_architecture.py:70`, `cifar_architecture_sweep.py:79`, `manifold_dim_probe.py:52` and six others. With the lazy version the main thread parked in `ProcessFunctionLibraryRuntime::RunSync → Notification::WaitForNotification` while every Eigen worker idled in `WaitForWork`: **seven minutes at 0% CPU, no error and no timeout**, which reads as a slow run rather than a hang. The same fit takes **11.3 s** with the bootstrap at import. Moved to module scope; the `prescription` smoke test now completes in about four minutes.

- **The `--gpu` flag was off-convention** and is now `--metal`, with `--gpu` kept as an accepted alias. Six canonical benchmarks spell it `--metal`; only this script and one other used `--gpu`.

- `docs/RESULTS.md` attributed the CIFAR-10 34-vs-19 gap to preprocessing. It is
  the neighbourhood size.

- `local_pca_dimension()` passed a possibly-`None` `radius` to `float()` on a
  path the type checker could not narrow.

## [0.14.0] - 2026-08-10

### Added

- **TVB brain scenes — real brain geometry on holographic hardware.**
  A new `--tvb-demo` mode in `waverider-voxel-viz` renders cortical surfaces
  and structural connectomes from
  [The Virtual Brain](https://www.thevirtualbrain.org/) to LFD quilts and HLD
  video, alongside the existing `--ct-demo` biomedical presets.

  Eight scene presets: `cortex`, `cortex_80k`, `cortex_hires`, `connectome`,
  `connectome_998`, `head_layers`, `macaque`, `macaque_connectome`, with
  `--tvb-percentile`, `--tvb-decimate`, `--tvb-smooth` and
  `--tvb-clear-cache`. The shared `--hld` / `--quilt` / `--still` / `--cast`
  flags behave exactly as they do for `--ct-demo`.

  ```bash
  waverider-voxel-viz --tvb-demo                                     # interactive
  waverider-voxel-viz --tvb-demo --tvb-dataset cortex --hld --out cortex
  waverider-voxel-viz --tvb-demo --tvb-dataset connectome \
      --quilt portrait --out connectome --cast
  ```

  The datasets themselves are loaded by **`quiltwright.tvb_data`**, new in
  quiltwright 0.3.0 — brain geometry is a scene source, like POV-Ray scenes
  and PyVista's example datasets, not manifold science, and quiltwright
  already downloads real subjects to put on a display. The ~337 MB
  `tvb-data` archive ([doi:10.5281/zenodo.10128131][tvb-doi], GPL-3.0) is
  fetched on demand and cached there; nothing is vendored into either
  package. Renderers exported here are `render_tvb_viewer`,
  `render_tvb_quilt`, `render_tvb_hld` and `render_tvb_still`, plus
  `TVB_PRESETS`. Full reference in
  [docs/waverider/tvb_data.md](docs/waverider/tvb_data.md).

  [tvb-doi]: https://doi.org/10.5281/zenodo.10128131

### Changed

- **Minimum `quiltwright` is now 0.3.0**, which introduces
  `quiltwright.tvb_data`.

### Removed

### Fixed

## [0.13.0] - 2026-08-09

### Changed

- **Holographic output moved to [quiltwright](https://github.com/suchanek/quiltwright).**
  `waverider.lfd`, `waverider.hld` and `waverider.povray` are now the
  `quiltwright` package, a new BSD-3 dependency. The code never imported
  anything from waverider — `lfd.py` needed only stdlib, numpy and pillow —
  while three unrelated consumers had grown around it: manifold
  visualisation, molecular rendering via proteusPy, and a POV-Ray scene
  archive. None of them should have to depend on the others.

  `from waverider import render_quilt, QUILT_PRESETS, cast_quilt, ...`
  continues to work: `waverider/__init__` re-exports the full holographic
  surface from quiltwright. Code importing the submodules directly
  (`from waverider.lfd import ...`) must switch to `quiltwright.lfd`.
  `waverider.voxel_viz` and its CLI are unchanged.

  Git history for the moved files is preserved in the quiltwright repository.

- **`kg` extra floors raised to the versions already in use.**
  `doc-kg>=0.15.3` → `>=0.21.1` and `pycode-kg>=0.19.2` → `>=0.21.4`. The lock
  file already resolved both to these versions; the declared minimums had drifted
  several minor releases behind, so a downstream consumer could have resolved the
  extra against a much older KG. No resolved version changed.

### Removed

- `src/waverider/lfd.py`, `src/waverider/hld.py`, `src/waverider/povray.py`
  and their tests and docs — see Changed, above.

### Fixed

- **`stop_quilt()` no longer calls `delete_playlist`.** The v0.12.0
  implementation followed bridge.js's documented `stopStudioPlaylist`
  pattern (`delete_playlist` then `show_window(false)`), but
  `delete_playlist` reliably hung Looking Glass Bridge 2.6.3 (macOS) —
  reproduced twice, once mid-video and once on a single still image,
  requiring a manual `kill -9` and relaunch of Bridge to recover. `stop_quilt()`
  now reaches the same end state (nothing visible, playback halted) via
  `transport_control_pause` + `show_window(false)` only, both independently
  verified safe. Confirmed against a live device: Bridge stayed responsive
  and the display went blank.

### Security

- **Known-vulnerable transitive and direct dependencies bumped in
  `poetry.lock`.** OSV.dev flagged pinned versions of `aiohttp`, `bleach`,
  `cryptography`, `gitpython`, `jupyter-server`, `mcp`, `mistune`, `msgpack`,
  `onnx`, `pillow`, `pydantic-settings`, `python-multipart`, `setuptools`,
  `soupsieve`, `starlette`, `torch` and `tornado`. Resolved via
  `poetry update --lock`; no `pyproject.toml` version bounds needed changing,
  so this is lock-only and does not affect downstream resolution. Re-verified
  clean against OSV.dev.

## [0.12.0] - 2026-08-04

### Added

- **`pause_quilt()` / `resume_quilt()` / `stop_quilt()`** in `waverider.lfd`
  (exported from `waverider`) — Bridge transport controls to complement
  `cast_quilt()`. Bridge has no `stop_playlist`/`pause_playlist` endpoint;
  a guessed name silently 200s with an empty body instead of erroring. The
  real endpoints (`transport_control_play`/`_pause`, `delete_playlist`)
  are confirmed against the [bridge.js](https://github.com/Looking-Glass/bridge.js)
  SDK source and documented in `docs/waverider/lfd.md` ("Control playback").

## [0.11.0] - 2026-08-04

### Added

- **`--ct-demo --quilt <device>`** — CT/MRI demo mode now renders Looking
  Glass light-field quilts (still or `--quilt-video` turntable MP4), not just
  HLD video. New `render_ct_quilt()` in `waverider.voxel_viz` mirrors
  `render_quilt_single()` for the CT isosurface scene; reuses the existing
  `--quilt-grid`, `--quilt-zoom`, `--cast`, `--frames`/`--fps`/`--orbit`
  flags, and the `--hld`/`--quilt` mutual-exclusivity check now applies to
  CT demo mode too.

## [0.10.1] - 2026-08-04

### Added

- **`docs/RESULTS.md`** — single landing page for all three headline results
  tables (Universal Bottleneck, zero-parameter classifiers, parameter
  efficiency) plus the two provenance notes (why d differs between tables; the
  CIFAR-100 cross-run baseline caveat) and the report-regeneration command.
  Linked from the README and `docs/INDEX.md`.

- **Typeset benchmark reports are now tracked** — 11 `*_report.pdf` files
  (2 CIFAR, 4 clinical, 5 others), 5.29 MB total, built from the committed
  `*_report.tex` with `pdflatex`. `benchmarks/canonical_tests/*.pdf` stays
  ignored; a `!…/*_report.pdf` negation admits only the reports, so ad-hoc build
  output is still excluded. Every file is 442–568 KB, inside the 1 MB
  `check-added-large-files` pre-commit guard.
- **`cifar10_report.md` and `cifar100_report.md`** — CIFAR were the only two
  datasets without a Markdown report, which is why the README linked their PDFs
  while every other row linked Markdown. Generated by `report_generator.py`
  alongside the `.tex`/`.pdf`, so all dataset rows are now uniform.

### Changed

- **README halved: 429 → 229 lines, no information deleted — relocated.**
  Headline Results keeps only the flagship Universal Bottleneck table; the
  other two tables and both provenance notes moved to `docs/RESULTS.md`, each
  represented inline by a one-line claim. The Algorithms section became "The
  Stack": one row per layer with all 17 module names inline, linking the
  existing per-component stack summary. Quick Start / Installation / Usage
  merged into one Getting Started. The Voxel Visualizer deep-dive shrank to a
  summary + image + three commands (dataset and scalar-field tables were
  already in `docs/waverider/voxel_viz.md`). Method condensed to one paragraph
  linking the paper and walker spec. Benchmarks kept three representative
  commands. Project Structure dropped — GitHub renders the tree and
  `docs/INDEX.md` maps the docs; the src/benchmarks/papers pointers moved into
  Getting Started.

- **README "Breaking News" section** — a short summary of the v0.10.0
  holographic output paths (`waverider.lfd` light-field quilts,
  `waverider.hld` Hololuminescent video, and the `--ct-demo` CT/MRI mode) with
  a runnable example, linking to `docs/waverider/{lfd,hld,voxel_viz}.md` for the
  full references. `lfd` and `hld` were also missing from the Algorithms table
  and are now listed there.

- **README reorganised.** The Voxel Visualizer deep-dive ran before Quick Start
  and Installation, so a first-time reader met a feature reference before any
  install instructions; it now follows Usage, keeping the get-running path
  contiguous.
- **Algorithms table completed and grouped.** It listed 8 of the 17 modules in
  `src/waverider`; the missing 9 are now present — `Turtle3D`, `Vector3D`,
  `discover_dimensionality`, `UniversalEmbedder`, `GeodesicEncoder`,
  `ManifoldAdam` (the Keras optimizer, previously easy to confuse with
  `ManifoldAdamWalker`, now explicitly distinguished), the three `backbone_*`
  modules, and `KnowledgeGraph`. Split into Core geometry / Dimensionality and
  embedding / Domain applications / Rendering.
- **CIFAR-100 parameter-efficiency row now cites the converged baseline.** It
  quoted 5.21% at 3.7M params, the `Standard (1024→512)` arm of the 30-epoch
  `cifar100_resnet_manifold_architecture_results.json` — a run in which all
  three trials diverged (test losses 23,371 / 30,574 / 46,555, against ~2.5 for
  the manifold arms). That made the comparison same-run, but measured the
  manifold against a network that failed to train. The row now cites the
  converged **21.31%** (loss 3.8, 100 epochs) from
  `cifar100_architecture_results.json`, so the accuracy ratio is **1.8×** rather
  than 7×; the 5.8× parameter reduction is unchanged. The accompanying note is
  rewritten as a plain caveat: it states that the baseline and manifold figures
  come from different runs, records the divergence as a finding in its own right
  (the 3.7M-parameter dense net is unstable at the 30-epoch setting), and no
  longer frames the diverged number as the point being made.
- **README documents why `d` differs between results tables.** Each benchmark
  run reports both a per-class maximum (`intrinsic_dim`) and a global mean
  (`global_dim`) at τ=0.90, and the tables cite different runs — CIFAR-10 is
  34/29 in `cifar10_architecture_results.json` but 19/16 in
  `resnet_manifold_architecture_results.json`. Previously the same dataset
  appeared with several different dimensions and no explanation.

### Removed

- **`kgdeps` dependency group and its `agent-kg` git dependency.** `agent_kg`
  is a private repository, so any resolution touching that group — including a
  full `poetry lock` — fails for anyone without access to it. The group was
  optional, so plain `poetry install` was unaffected. Nothing in `waverider`
  imports `agent_kg`.

### Fixed

- **Four permanently-broken README links.** The CIFAR-10 and CIFAR-100 result
  rows linked to `cifar10_report.pdf` / `cifar100_report.pdf`, but
  `benchmarks/canonical_tests/*.pdf` was gitignored, so those files were never
  tracked and the links could not resolve on github.com. The reports are now
  built and tracked (see Added), and every dataset row links its `*_report.md`
  uniformly.
- **Stale CIFAR benchmark reports regenerated.** Both `cifar10_report.tex` and
  `cifar100_report.tex` were committed from an April 2026 run and had drifted
  from the results JSONs the README cites — the CIFAR-10 report gave an
  intrinsic d of 33, a best accuracy of 0.5204 and 4,795 params, against
  34 / 0.5167 / 5,076 in `cifar10_architecture_results.json`. Both are
  regenerated with `report_generator.py` and now agree with the README:
  CIFAR-10 from `cifar10_architecture_results.json`, CIFAR-100 from
  `cifar100_resnet_manifold_architecture_results.json` (the source of both
  figures in its README row — the 5.21% baseline and the 38.3% @ 644,262
  ManifoldResNet-UB result). The CIFAR-100 report's architecture table is now
  byte-identical to the one kept in the sister repo.
- **README intrinsic-dimension and noise figures reconciled with the results
  JSONs.** The opening paragraph put CIFAR-10 at 33 intrinsic dimensions,
  carried over from the stale report above; the current
  `cifar10_architecture_results.json` gives 34 (per-class max) / 29 (global
  mean). The parameter-efficiency table paired an intrinsic d of 34 with a
  noise figure of 99.1% derived from the *global* dimension 29 (98.9% at
  d=34), and rounded Tiny ImageNet's 99.84% up to 99.9%.
- **README dimension-probe claim corrected to match the paper.** The section
  stated the w\*-neuron bottleneck decomposes into "d\* geometry dimensions and
  C−1 class-separation dimensions". Per Table 8 of `waverider_jmlr.pdf`, the
  geometry and class components *sum* to d\*: k₉₀ = 7 and n_extra = 9, with
  7 + 9 = 16 = d\* and 9 = C − 1. The worked example directly below the claim
  already gave 7, contradicting it.
- **Rendering-capability probe no longer crashes collection on headless
  machines.** `tests/test_hld.py` and `tests/test_lfd.py` each ran an identical
  `_can_render()` probe at module import time, wrapped in `try/except
  Exception`. VTK aborts with SIGSEGV rather than raising when no usable OpenGL
  implementation is reachable, so the guard could not contain it and a bare
  `pytest` died during collection (exit 139) before any test ran. The probe now
  lives in `tests/render_probe.py` and executes in a subprocess, turning the
  crash into an inspectable exit code: `pytest` reports 281 passed / 9 skipped
  without a display, and the full 290 still run under one (`xvfb-run -a
  pytest`).

## [0.10.0] - 2026-08-02

### Added
- **`waverider.lfd` (`src/waverider/lfd.py`)** — Looking Glass *light-field* holographic output for any PyVista scene. Sweeps the plotter camera across a device's view cone (35° standard) with **off-axis asymmetric-frustum projections** (VTK window-centre shear, focal plane pixel-identical across views — the geometric requirement for the display to fuse them), then tiles the views into a **quilt** PNG with the `_qs<cols>x<rows>a<aspect>` filename convention Bridge/Studio auto-detect. Public API: `QuiltSpec` dataclass, `QUILT_PRESETS` (the 9 official ideal-quilt device presets — Portrait, Go, 16″/27″/32″ landscape & portrait, 65″), `render_quilt`, `render_quilt_video` (turntable + arbitrary `on_frame(i)` animation, MP4 per the quilt-video spec: H.264/HEVC + `yuv420p`), `save_quilt`, and `cast_quilt` (live display via the local Looking Glass Bridge HTTP orchestration API).
- **`waverider.hld` (`src/waverider/hld.py`)** — Looking Glass *Hololuminescent Display* (16″/27″/86″ HLD) output, a separate device family that plays ordinary 2-D video (pure white renders invisible). Renders a slow turntable orbit to the official master spec (3840×2160 16:9, HEVC, bt709, 30/60 fps) on a white background with safe-area framing and a soft contact shadow. Public API: `HLD_RESOLUTION`, `HLD_SAFE_MARGINS`, `render_hld_video` (with `on_frame(i)` hook), and `style_plotter_for_hld`.
- **`waverider-voxel-viz` holographic flags** — `--quilt <device>` (still quilt), `--quilt-video` / `--frames` / `--fps` / `--orbit` (turntable quilt MP4), `--quilt-grid CxR` and `--view-cone` (view-count / depth overrides), `--cast` (push to a connected Looking Glass via Bridge), and `--hld` / `--no-shadow` (HLD video master). `--hld` and `--quilt` are mutually exclusive (different device families).
- **`docs/waverider/lfd.md`** and **`docs/waverider/hld.md`** — CLI + API references for the two output paths, including the device-preset table, Bridge/Studio and HLD Author setup, view-count guidance, and composition tips. Both spell out the light-field-vs-HLD distinction so users render for the device they actually own.
- **`tests/test_lfd.py`** and **`tests/test_hld.py`** — cover quilt-spec geometry (view 0 = bottom-left, left-to-right / bottom-to-top tile ordering, tile-origin bounds, official preset table), off-axis view-offset symmetry and cone extent, filename convention, ffmpeg encode-arg spec (H.264 vs HEVC, `yuv420p`, odd-size padding, HLD bt709 + 30/60-fps guard), and (when PyVista/ffmpeg are present) end-to-end render of quilts, quilt videos, and HLD masters — asserting the subject stays inside the HLD safe area on a pure-white background.
- **CT / MRI demo mode** (`--ct-demo`) in `voxel_viz.py` — bypasses ManifoldModel entirely. Loads one of five PyVista built-in biomedical volumes (`brain`, `full_head`, `head_2`, `whole_body_ct_male`, `whole_body_ct_female`), extracts layered isosurfaces for skin / tissue / bone using per-dataset presets (`CT_PRESETS`), and opens an interactive viewer or encodes a 10-second HLD turntable video. New public API: `CT_PRESETS`, `render_ct_viewer`, `render_ct_hld`, `render_ct_still` (single 3840×2160 PNG, no ffmpeg). New CLI flags: `--ct-demo`, `--ct-dataset`, `--ct-isovalues`, `--zoom`, `--still`.
- **`render_hld_still()` in `waverider.hld`** — exports a single HLD-resolution PNG (3840×2160, white background, safe-area framed) without invoking ffmpeg. Useful for previews and signage systems that accept still images.
- **`zoom` parameter** on `style_plotter_for_hld()` and `render_hld_single()` — extra camera zoom applied after safe-area framing so portrait-shaped subjects (brains, whole-body CT) fill the 16:9 landscape frame. Default 1.8 for CT demo, 1.0 for manifold mode.
- **`zoom` parameter** on `render_quilt()`, `render_quilt_video()`, and `render_quilt_single()`, exposed as `--quilt-zoom` (default 1.6). Dollies the camera rather than narrowing the view angle, preserving the ~14° FOV the parallax geometry assumes while the subject fills the frame — perceived depth scales with on-screen size. Measured on the iris manifold: subject coverage 35%→85% of frame width, mean inter-extreme-view difference 15.1→51.0. The video path applies it on frame 0 only, since `render_quilt()` leaves the camera dollied and re-applying per frame would compound into a creeping zoom-in.
- **`--quilt-scalar-bar` flag** — the colour scale bar is now **off by default** for quilt output (it was always drawn). A 2-D overlay is pinned to the focal plane and reads as a flat pane cutting through the hologram; pass the flag to restore it.
- **`dark_bg` parameter** on `add_floor_shadow()` — flips the shadow gradient (centre→dark grey, rim→black) for dark-background viewers; default `False` keeps the HLD white-background ramp (centre→grey, rim→white).
- **`docs/waverider/voxel_viz.md`** — new comprehensive reference covering both manifold mode and CT/MRI demo mode: dataset tables with dimensions and modalities, isosurface preset tables, full CLI argument references for both modes, programmatic API examples, Looking Glass output pipeline, and design notes for the shadow disc and PCA projection.
- **GitHub Actions CI** (`.github/workflows/ci.yml`) — lint (`ruff format --check` + `ruff check`), type-check (`ty check src/`), and test (`pytest -m "not integration"`) jobs on push/PR to `main`, following the pycode_kg/doc_kg pattern: Python 3.12, Poetry with in-project venv, cache keyed on `poetry.lock`. The test job installs `--only main,dev`, deliberately omitting the `viz` group and `kg` extras — render/ffmpeg tests skip themselves, and the quilt-geometry, view-offset, and encode-spec tests still run headless (278 passed / 12 skipped in a simulated lean install).
- **GitHub Actions release workflow** (`.github/workflows/release.yml`) — on `v*` tags, builds wheel + sdist and creates the GitHub Release from `release-notes.md`.

### Changed
- **`pyproject.toml` migrated to PEP 621**, matching pycode_kg and doc_kg. Package metadata, runtime dependencies, extras, URLs, and the console script now live under `[project]` / `[project.optional-dependencies]` / `[project.urls]` / `[project.scripts]`; `[tool.poetry]` retains only `packages`. This clears the Poetry 2.x deprecation warnings on `[tool.poetry.repository]`, `[tool.poetry.extras]`, and `[tool.poetry.scripts]`. Poetry *groups* (`dev`, `benchmarks`, `viz`, `kgdeps`) are kept as-is — they are not deprecated and have no PEP 621 equivalent. Verified by rebuilding the wheel: correct `License-Expression: Elastic-2.0`, `Requires-Python`, `Provides-Extra: kg` with extra-gated deps, and an intact `waverider-voxel-viz` entry point.
- **Type checking moved from mypy to `ty`** (Astral), matching pycode_kg and doc_kg. `[tool.mypy]` and its per-module overrides are replaced by `[tool.ty.environment]` / `[tool.ty.rules]` / `[[tool.ty.overrides]]`, carrying the same documented exemptions across: `turtle3D` (legacy proteusPy typing), `manifold_model` + `manifold_observer` (fields are `None` only before `fit()`), and `voxel_viz` (PyVista's `functools.wraps` decorators, which ty resolves to the wrapper signature). ty is stricter than mypy here — 89 diagnostics on first run against mypy's 2 — and now reports **All checks passed**.
- **Dropped pylint** in favour of ruff alone, again matching the other two repos. `[tool.pylint.messages_control]` and the pylint pre-commit hook are gone. Four of the five rules it enabled have ruff equivalents (`BLE001`, `B023`, `PLC0415`, `F821`); cyclic-import detection (`R0401`) has none and is the one capability lost.
- **`.pre-commit-config.yaml`** — pylint and mypy hooks removed, `ty` hook added, ruff bumped `v0.9.10` → `v0.15.13` and switched to the `ruff-check` id. Hook order now mirrors doc_kg.
- **`waverider.looking_glass` renamed to `waverider.lfd`** (`looking_glass.py` → `lfd.py`, `tests/test_looking_glass.py` → `tests/test_lfd.py`, `docs/waverider/looking_glass.md` → `docs/waverider/lfd.md`). The old name implied it covered all Looking Glass hardware, but HLDs are Looking Glass products too and live in `waverider.hld`. The modules now name the *display technology* they target — `lfd` (light-field / quilt) and `hld` (hololuminescent) — matching the split users actually have to reason about. No deprecation shim: the module has not shipped in a release.
- **`src/waverider/voxel_viz.py`** — extracted the single-scalar scene assembly into a shared `_compose_single_scene()` helper (used by `render_single`, the new `render_quilt_single`, and `render_hld_single`) so interactive, quilt, and HLD output stay visually identical; the helper takes `sliceable` (interactive slice widget vs static orthogonal slices for off-screen capture) and `scalar_bar` (disabled for HLD, where 2-D overlays breach the safe area).
- **`src/waverider/__init__.py`** — re-exports the new Looking Glass and HLD public API alongside `render_quilt_single` / `render_hld_single`.
- **`pyproject.toml`** — adds `imageio-ffmpeg >= 0.5` to the `viz` group for bundled ffmpeg quilt/HLD video encoding.
- **`README.md`** — Voxel Visualizer section expanded to cover both manifold mode and CT/MRI demo mode with updated CLI examples and dataset list; link updated to `docs/waverider/voxel_viz.md`.
- **`docs/waverider/hld.md`** — corrected all resolution references from portrait 2160×3840 to landscape 3840×2160; updated HLD Author workflow description to match actual app behaviour.

### Removed

### Fixed
- **`graph_reasoner` imported `TurtleND` from `proteusPy`** — a leftover from when the module lived in that package (its docstring still said so). proteusPy is an *optional* `kg` extra, so `tests/test_graph_reasoner.py` could not even be collected in an install without it, which would have failed CI on the first run. The two `TurtleND` classes are API-identical (27 members, no differences either way), so the import now points at `waverider.turtleND` and the core package no longer depends on an optional extra.
- **`BackboneEmbedder._embed_discrete`** — replaced a stale `# type: ignore[index]` on `self.codebook_` with a real pre-condition assert, matching the pattern established in `81f7289`.
- **`cast_quilt()` silently did nothing** — Looking Glass Bridge's HTTP API requires `PUT`; the client sent `POST`, which Bridge answers with `200 OK` and an empty body. The orchestration token came back empty and every subsequent call (`show_window`, `insert_playlist_entry`, `play_playlist`) no-opped without raising, so `--cast` reported success while nothing reached the display. An empty token now raises `RuntimeError`. Verified end-to-end against Bridge 2.6.3.
- **`16-landscape` quilt preset** corrected from 7×7 @ 5999×5999 (49 views) to **8×6 @ 7680×4320, aspect 1.77778 (48 views)**, and its view cone from the 35° default to **50°** — the values Bridge reports as `defaultQuilt`/`viewCone` for a Gen3 16″ landscape panel (`hardwareVersion` `16_gen3_l`). The old figures cost a third of the available look-around.
- **`HLD_RESOLUTION`** corrected from `(2160, 3840)` (portrait) to `(3840, 2160)` (landscape) — HLD Author rejects portrait input with "Expected 3840×2160, Got 2160×3840".
- **Stale docs** — `--hld` CLI help described a `2160x3840→3840x2160` conversion that no longer happens (the renderer targets 3840×2160 directly); `voxel_viz.md` pointed at `pyvista.examples.QUILT_PRESETS` instead of `waverider.lfd.QUILT_PRESETS`; `test_hld.py` still asserted the portrait master resolution.
- **Floor shadow on dark background** — `add_floor_shadow()` with default `cmap="Greys"` mapped 0→white, making the entire disc appear as a bright glow on black backgrounds. The new `dark_bg=True` path uses `cmap="Greys_r"` with `clim=(0, 3.0)` so the disc reads correctly (centre≈#555555, rim fades to black).

### Chore
- **`.gitignore`** — `*.mp4` added to exclude HLD and quilt video render outputs (large binaries, regenerable).

## [0.9.0] - 2026-05-26

### Added
- **`UniversalEmbedder` (`src/waverider/universal_embedder.py`)** — geometry-grounded, modality-agnostic dimensionality reducer with the same `fit` / `transform` / `fit_transform` surface as `sklearn.decomposition.PCA`. Discovers d\* from local manifold geometry (`ManifoldModel` under the hood) and then auto-selects a coordinate strategy via the **Manifold Linearity Index** `MLI = global_d_at_τ / d*`:
  - `MLI ≤ mli_threshold` (default 3.0) → **`"pca"`** strategy: global linear projection sized to d\* (lossless rotation, optimal for near-linear data — most tabular/image datasets).
  - `MLI > mli_threshold` → **`"turtle"`** strategy: BFS Procrustes-transported TurtleND frames + k-means++ anchors, with class-balanced anchor selection when `y` is supplied (optimal for genuinely curved manifolds — proteins, molecular conformations).
  - Explicit modes `"pca"` / `"turtle"` / `"tangent"` (raw sign-corrected PCA frames, no Procrustes transport) bypass auto-selection. All strategies output `(n, d*)` or `(n, n_components)` float32 arrays. Exposes `d_star`, `strategy`, `mli`, and a `manifold_summary` dict for downstream logging.
- **`tests/test_universal_embedder.py`** — 362 lines covering construction/repr, mode validation, shape & dtype invariants across all four modes, MLI dispatch behaviour on swiss-roll vs linear vs tabular fixtures, and the sklearn-PCA drop-in contract.
- **`CIFAR10_CLAIM_VERIFICATION.md`** — audit report verifying the README's CIFAR-10 "+8.5 pp over ResNet" claim against the raw JSON. Confirms the number is reproducible from [`resnet_manifold_architecture_results.json`](benchmarks/canonical_tests/resnet_manifold_architecture_results.json) (4 trials × 60 epochs): ManifoldResNet-UB+Drop reaches 71.83% ± 0.60% at 36,942 params vs ResNet baseline 63.26% ± 3.09% at 47,978 params (+8.57 pp at 23% fewer parameters). Includes a "What 'Matched' Means" section spelling out that the two architectures share topology, residual primitive, optimizer, and training schedule — differing only in filter width (32 → w\*=28) and added dropout=0.3.
- **`AGENT_BRIEF_CIFAR10_CLAIM.md`** — the verification request that triggered the audit; kept in-tree as a traceable provenance record alongside the report it produced.
- **`README.md` — Manifold Voxel Visualizer section** — new dedicated section under the Algorithms table with the visualizer's hero figure, CLI examples (helix / iris / cifar10 / breast_cancer / off-screen), per-voxel scalar-field inventory (`density`, `curvature`, `height`, `intrinsic_dim`, `class_vote`), built-in dataset catalogue, and links to the CLI+API reference, USAGE examples, and method paper. Algorithms table gets a new `Voxel Visualizer` row pointing at `waverider.voxel_viz` / `waverider-voxel-viz`.

### Changed
- **`README.md` — UB headline table**:
  - Column header renamed `ManifoldResNet-UB` → `ManifoldResNet-UB+Drop` to honestly attribute the headline numbers to the dropout variant (bare UB without dropout underperforms — verified per-dataset against the JSONs).
  - Per-row stats re-aligned to JSON-computed values (sample std over 4 trials), e.g. CIFAR-10 `71.8% ± 0.5%` → `71.83% ± 0.60%`; ResNet baseline `63.3% ± 2.7%` → `63.26% ± 3.09%`; Fashion-MNIST and MNIST rows likewise re-synced. Δ-column now also states the parameter savings as a percentage (23% / 28% / 38% fewer than the matched ResNet baseline).
  - New footnote under the table points readers to the raw `resnet_manifold_architecture_results.json` (CIFAR-10) and `mnist_ub_phase_boundary_*_results.json` (MNIST/Fashion-MNIST) so a cloning reviewer can recompute the means and stds directly.
  - Dead links to `cifar10_report.md` / `cifar100_report.md` (which never existed in markdown form) redirected to the existing `cifar10_report.pdf` / `cifar100_report.pdf`.
- **`README.md` — file tree** refreshed to list `docs/INDEX.md`, `docs/USAGE.md`, and the `waverider-voxel-viz` CLI alongside `voxel_viz.py`.
- **`pyproject.toml`** — section-header comment retitled `CodeKG / DocKG index configuration` → `PyCodeKG / DocKG index configuration` to match the renamed package.
- **Version bump 0.8.1 → 0.9.0** (`pyproject.toml`, `src/waverider/__init__.py`) — minor bump for the new `UniversalEmbedder` public API surface. `__init__.py` now imports and re-exports `UniversalEmbedder`; module-header docstring lists it alongside the other core components and gains an explicit `License: Elastic 2.0` line.

### Removed

### Fixed

## [0.8.1] - 2026-05-25

### Changed
- **`CITATION.cff`** — `doi` field activated with the minted Zenodo identifier `10.5281/zenodo.20383651`.
- **`README.md`** — DOI badge (header + Citation section) wired to the live Zenodo concept-DOI badge (`zenodo.org/badge/1234120398.svg`); prose citation now resolves to `https://doi.org/10.5281/zenodo.20383651`; BibTeX entry replaces the placeholder `note` with a proper `doi` field.

## [0.8.0] - 2026-05-25

### Added
- **`CITATION.cff`** — machine-readable citation metadata (ORCID, affiliation, version, license, keywords) for Zenodo attribution and citation-aware tooling.
- **`cifar100_analysis.md`** — new persistent analysis file (replaces auto-generated `cifar100_report.md`, which was clobbered on every run). Contains manifold discovery results, full architecture comparison table, Key Findings, τ/d sweep table with three structural findings, and design rule.
- **`cifar100_tau_sweep_results.json`** — serialised results from the τ/d sweep (9 d-values, PCA+MLP + IntDim, patience=10 early stopping). Best: Intrinsic Dim d=75 → 25.70% ± 0.39% at 13,300 params, +4.37 pp vs Standard at 279× fewer parameters.
- **Early-stopping support in `cifar100_manifold_architecture.py`** — `--patience` flag (default 10) adds `EarlyStopping(monitor="val_accuracy", restore_best_weights=True)` uniformly to all architectures. `EpochHeartbeat` callback prints periodic epoch/acc/val_acc progress. `run_trial()` now returns `best_val_acc`, `best_val_epoch`, and `stopped_epoch` metadata. `patience` is now persisted in the results JSON.
- **`--tau-sweep` mode** — Phase 4 sweeps d across τ-derived values `{d*(τ) for τ ∈ {0.80,0.85,0.90,0.95}}` plus fixed grid `{50,75,100,150,200}`, training PCA+MLP and Intrinsic Dim only, saving `cifar100_tau_sweep_results.json`.
- **`--no-plot` flag** in `cifar100_manifold_architecture.py` and `cifar10_manifold_architecture.py` via `argparse.BooleanOptionalAction`.
- **`--plot-only` flag** — all canonical benchmark scripts (CIFAR-10, CIFAR-100, CIFAR-100+ResNet, Digits, MNIST, Iris, Iris Adam-vs-Manifold, Iris ManifoldAdamWalker, Clinical/Disease, Tiny ImageNet, ResNet) now accept `--plot-only` to regenerate the results figure from an existing JSON file without re-running training. Enables fast figure-tweak cycles after long runs.

### Changed
- **`README.md`** — added DOI badge placeholder and new **Citation** section (prose citation + BibTeX); both wired with `TODO` stubs for the Zenodo DOI/badge ID to fill in after repository activation.
- **`cifar100_report.md` → `cifar100_analysis.md`** — renamed to protect from overwrite by `report_generator.py`. Analysis section updated with re-run numbers (patience=10, uniform early stopping on all architectures):
  - Standard (with early stopping): 21.31% ± 0.28% (was 20.44% without early stopping; stopped at ep18)
  - Intrinsic Dim PCA→100D: 25.60% ± 0.12% (+4.29 pp, 184× fewer params)
  - Manifold + ManifoldAdam (d=100): 24.02% ± 0.64% (new; early stopping helps gradient-projection)
  - Manifold (d=100): 20.89% ± 0.19% (was 19.12% without early stopping)
- **`benchmarks/tf_setup.py`** — CPU is now the default device (not forced); universal `--gpu`/`--metal` argv detection added regardless of `gpu_flag` param. Device label changed from `"CPU (forced)"` to `"CPU"`.
- **`docs/waverider/waverider.md`** — comprehensive update to CIFAR-100 sections:
  - Abstract/intro: Standard accuracy updated to 21.31% (early-stopping baseline)
  - §4.5 evaluation description updated to "100 epochs max, patience=10 early stopping (all architectures)"
  - Finding 11 table: Standard updated 20.44% → 21.31%, IntDim d=100 updated 25.56% → 25.60%, Manifold updated 19.12% → 20.89%, new Manifold+ManifoldAdam row
  - Finding 9 efficiency frontier: Standard updated 20.44% → 21.31%, gap updated to +4.39 pp
  - Scorecard §5.6: Standard updated to 21.31%
  - τ/d sweep design rule extended to note optimal d ≈ 0.75×n\_classes
  - Finding 8 table refreshed with 60-epoch / 5-trial CIFAR-10 numbers (d\*=34); analysis section expanded with overparameterization diagnosis and PCA warm-start recommendation.
- **`papers/manifold_classification/DATA.md`** — CIFAR-100 Run A updated to re-run results (uniform early stopping, 100 epochs max, patience=10); Run B authoritative Standard reference updated 20.44% → 21.31%; Run C crossover note updated. CIFAR-10 section updated with 60-epoch / batch-512 results, prior-run row archived for comparison, analysis notes added for ManifoldAdam gradient-projection pathology and cold-init fix.
- **`mnist_ub_phase_boundary`** — replaced `verbose=1` with a `_ThrottledProgbar`
  callback that redraws the Keras progress bar every 5% of steps per epoch,
  reducing terminal I/O overhead on long runs without losing live feedback.
- **README UB table** — updated with 60-epoch / 4-trial results: Fashion-MNIST
  UB+Drop 88.38% ± 0.32% (+5.5 pp over ResNet, fewer params); MNIST UB+Drop
  98.98% ± 0.18% (within 0.3 pp of ResNet, 38% fewer params). CIFAR-10
  parameter-efficiency row updated (d\*=34, 724×, 49.12% @ 5,076 params).
- **`cifar10_report.md` → `cifar10_analysis.md`** — renamed; refreshed with
  60-epoch / 5-trial / batch-512 results: d\*=34 (truck class drives the
  ceiling), 724× parameter reduction, PCA+MLP achieves 95.1% of standard
  accuracy (49.12% vs 51.67%). Added analysis: 43pp train–test gap in Standard
  MLP reveals memorization; ManifoldAdam on overparameterized arch regresses
  5.4pp vs vanilla Adam; cold-init projection layer identified as root cause for
  Manifold/Wide-Manifold underperformance vs PCA+MLP.
- **Plot layout** — all canonical benchmark scripts: figure height increased,
  bottom-row grid-spec ratio raised to 1.2, `hspace` increased to 0.55; x-axis
  tick labels rotated from 30° to 45° with `ha="right"` alignment to prevent
  label overlap in accuracy and parameter-count bar charts.

### Benchmarks
- **CIFAR-100 flat-MLP re-run (3 trials, patience=10, batch=256)** — controlled comparison with uniform early stopping across all seven architectures. Standard converges fast (stopped ep18) to 21.31%; Intrinsic Dim d=100 converges slowly (stopped ep65) to 25.60%. Even at Standard's val-peak, manifold-informed model wins by +4.29 pp at 184× fewer parameters.
- **CIFAR-100 τ/d sweep (3 trials, patience=10, 100 epochs max)** — optimal PCA compression d=75 (not n\_classes=100); crossover from PCA+MLP to IntDim winning at d≈50; geometric τ-values (d=13–21) insufficient for 100-class discrimination; design rule established: optimal d ∈ (d\*, n\_classes), empirically ≈0.75×n\_classes.
- **UB phase boundary — MNIST** (60 epochs, 4 trials): ResNet 99.27% ± 0.12%
  (47,338 params); UB+Drop 98.98% ± 0.18% (29,110 params) — matched at 38%
  fewer params. Whitney-dominated regime (C=10 ≤ d\*=16) confirmed.
- **UB phase boundary — Fashion-MNIST** (60 epochs, 4 trials): UB+Drop wins
  at 88.38% ± 0.32% vs ResNet 82.85% ± 2.25% — **+5.5 pp with 38% fewer
  params**. UB theorem prediction confirmed on the harder dataset.

## [0.7.1] - 2026-05-23

### Added
- **`benchmarks/tf_setup.py`** — shared TensorFlow bootstrap module replacing
  ~25 lines of duplicated setup boilerplate across all benchmark scripts.
  Accepts `gpu_flag` and `argv` parameters so Metal GPU benchmarks can be
  enabled with `--metal` without touching individual scripts.
- **`__init__.py`** files in `benchmarks/`, `benchmarks/canonical_tests/`,
  `benchmarks/canonical_tests/clinical/`, and `benchmarks/manifold_model/`
  to enable package-style imports (`from benchmarks.tf_setup import …`).

### Fixed
- **macOS import-order deadlock** — all benchmark scripts now import `tensorflow`
  before `numpy` / `sklearn` to prevent Arrow's `libarrow.dylib` from binding
  TensorFlow's `_AbslInternalPerThreadSemWait_*` symbols first, which caused
  non-deterministic deadlocks on the first `model.fit()` call on Apple Silicon.
- **`manifold_optimizer`** — `import keras` reordered to precede numpy and
  sklearn imports, consistent with the package-wide TF-first policy.
- **`mnist_manifold_model`** — `tensorflow` promoted from deferred local import
  inside `main()` to module-level, consistent with all other benchmark scripts.
- **`mnist_ub_phase_boundary`** — `verbose=0` changed to `verbose=1` in
  `model.fit()` so training progress is visible during long runs.

### Changed
- Reformatted long function-call argument lists across all canonical benchmark
  scripts to Black's multi-line style (one argument per line, trailing comma).
- Minor style fixes across source modules: comment alignment, forward-reference
  type hints replaced with bare names, removed stray blank lines in tests.

## [0.7.0] - 2026-04-15

Initial public release of the WaveRider geometric ML stack.

### Core Components
- **`ManifoldModel`** — zero-parameter classifier operating entirely in tangent space; local PCA geometry drives both fit and predict; vectorized fit and predict via chunked BLAS GEMM for production-scale throughput
- **`TurtleND`** — N-dimensional navigational primitive with Givens-rotation orthonormal frame update; formal specification in `docs/turtlend/`
- **`ManifoldWalker`** / **`ManifoldAdamWalker`** — Riemannian gradient descent and Adam-momentum descent in tangent space
- **`ManifoldObserver`** — (N+1)-dimensional extrinsic observer hovering above the manifold surface
- **`GeodesicEncoder`** — ambient → tangent-projected geodesic distance coordinates with k-means++ anchor selection
- **`voxel_viz`** — interactive 3-D manifold anatomy tool: projects observer field onto a 3D PCA subspace, rasterizes into an N³ voxel grid (density / curvature / height / intrinsic_dim / class_vote), renders with PyVista orthogonal slice planes; headless PNG export; `waverider-voxel-viz` CLI entry point

### Benchmarks
- **Clinical Manifolds** — ManifoldModel benchmarked on six disease datasets (Alzheimer's, Breast Cancer, Dermatology, Diabetes, Heart Disease, Parkinson's); wins on Heart Disease with **zero trainable parameters** and an average **80× parameter reduction** vs. standard MLPs
- **CIFAR-10** — best manifold-informed model (4,795 parameters, PCA+MLP) achieves 48.70% vs 52.04% for a 3,676,682-parameter standard architecture — **766× parameter reduction** at 93.6% of standard performance; intrinsic d*=33
- **CIFAR-100** — Intrinsic Dim head achieves 25.29% vs 20.44% for Standard MLP (+23.8% relative, 184× parameter reduction)
- **MNIST, Iris, Digits, Tiny ImageNet** — full architecture sweep results locked in `benchmarks/canonical_tests/`
- **Protein Backbone** — Ramachandran plot rediscovery from raw (φ, ψ) angles via proteusPy; window13 achieves 0.906 accuracy, intrinsic d*=16; per-class ordering H (9.6) < E (10.0) < C (10.7) — biologically correct

### Papers Included
- `papers/waverider_article/waverider_jmlr.tex`: WaveRider full-stack JMLR draft
- `papers/manifold_classification/manifold_classification.tex`: manifold-informed architecture paper
- `papers/clinical_manifolds/clinical_manifolds.tex`: clinical disease manifolds paper
- `papers/voxel_viz/voxel_viz.tex`: Manifold Voxel Visualizer paper
- `docs/turtlend/turtlend.tex`: TurtleND formal paper (submitted TMLR 2026-04-14)
- `docs/ub_theorem/ub_theorem.tex`: Universal Bottleneck Theorem paper
