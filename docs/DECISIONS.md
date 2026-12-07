# Design decisions

Each entry says what was chosen, why, and what was tried and dropped.

## 1. Four verdicts, not two
`PRESENT`, `ABSENT`, `UNCERTAIN`, `NOT_VISIBLE_IN_VIEW`. A hidden part cannot be judged (56 % of case-1 parts and
75 % of case-2 parts are hidden), and an inspection system that is not sure must say so: a missed missing part
costs far more than a second look.

## 2. Geometry first, appearance second
CAD-versus-photo pixel comparison does not work (different colours, materials and background). The evidence is:

| id | cue | absent parts look like |
|---|---|---|
| E1 | edge fit: mean distance of the expected part outline to photo edges after a local search of ±0.45 diameters, as % of the part's diameter | high (no matching edges) |
| E2 | brightness inside the part minus a surrounding ring (CIE L*) | low or negative (bare plate, dark hole) |
| E3 | texture: grey-level spread inside, gradient energy inside vs ring, edge density | low (flat patch) |

No single cue works on its own: present heads in case 1 reach 8.9 % edge distance while the missing case-2 bolts
sit at 9 to 16 % (their round holes still produce edges), so the cues are fused.

## 3. Shape-based part classes
Names are unreliable (see DATA_FINDINGS.md), so washers, bolt heads and so on are recognised from the cleaned
silhouette. A YAML override file can force a class per stencil or name pattern for a new dataset.

## 4. Registration in gated stages
1. coarse chamfer search of the housing outline over scale and translation,
2. translation ECC on an edge-proximity band around that outline,
3. similarity fit to the per-part local snaps (exhaustive pairwise search, deterministic).

Each stage must lower the median part edge distance by at least 3 % or it is rejected and logged. Without that
margin the coarse stage flipped between near-identical photos and once moved a small nut onto the dark housing
interior. A full affine ECC did not converge on the cluttered case-1 photo, so ECC is translation-only.

Measured: on case 1 only the part stage is accepted (median edge distance 17.8 % → 13.2 %); on case 2 coarse and
part stages are accepted (11.1 % → 8.9 %). On a case-2 photo warped by a known shift (up to 90 px and 1 % scale)
the result follows the warp to within 6 px at every part. A noise image falls back to identity.

**Presence evidence uses the housing-level transform; the part-level transform is used for overlays and
placement residuals.** If the parts being judged also set their own expected positions, a missing bolt could
pull the fit towards where it should be. With this split the acceptance table passes; with the part-level
transform for evidence, the hand-set rules lost bolt 24 in TestImage 1.

## 5. Calibrated decisions with abstention (no hand-set thresholds in the default path)
* **Data**: synthetic defects made by editing parts that the pipeline sees as present: flat fill (like
  TestImage 1), smooth noise (like TestImage 3) and an empty bolt hole (like case 2), plus photometric jitter
  and a random shift of the expected outline. Per-pixel noise was dropped: it fired the edge detector everywhere
  and made "degraded" parts look present. Inpainted removals were dropped too: inpainting a bolt head from its
  surroundings fills it with the bright washer, a blob no real missing bolt looks like, and it taught the model to
  ignore the centre-brightness cue. That change was made after inspecting the misses on the real photos (2 of 5
  found before, 4 of 5 after, in leave-one-assembly-out), so the benchmark is not fully blind.
* **Cues**: the five E1-E3 values plus centre-versus-ring brightness (mean L* of the inner half of the part, by
  distance to its outline, minus the ring). On the real photos it is +9 to +43 for present bolt heads and -2 to
  -19 for the four missing ones.
* **Model**: logistic regression per class on the six evidence values.
* **Thresholds**: cross-conformal by seed part. `tau_hi` keeps the out-of-fold false-alarm rate on present parts
  ≤ β = 5 %, `tau_lo` keeps the rate of absent parts called present ≤ α = 5 %. Between them: `UNCERTAIN`.
  Classes with enough data get their own thresholds, so poorly separated classes (washers) do not widen the band
  of well separated ones. With the shipped calibration, 7 % of out-of-fold bolt-head samples land in the uncertain band against 72-81 % for washers, side and small fasteners.
* **Guards**: a class never seen in calibration, or evidence far outside the class's calibration envelope
  (squared Mahalanobis distance > χ²₆ 0.999 quantile), returns `UNCERTAIN`. Both guards came from the
  leave-one-assembly-out run: a model fitted on case 2 had never seen a washer and called all case-1 washers
  absent; another called case-1's side bolt absent because case-2 side bolts look different.
* **Fallback**: the reference prototype's transparent rules remain available (`--rules`, and automatically when
  no `calibration.json` exists). Their thresholds were set by hand on the five provided photos.

## 6. Misplacement flag is off by default
A wide search (±1.6 diameters) for a displaced part locks onto sibling bolts and bedsheet texture on these photos
(it "found" displacements of about 2 diameters for parts that had not moved), and the narrow residual after
registration does not separate the displaced bolt in TestImage 2 (0.10 diameters) from normal residuals
(up to 0.6 diameters for washers, 0.45 for bolt 22). Placement residuals are still reported per part. Reliable
misplacement needs instance segmentation of the real part (see ARCHITECTURE_P2.md).

## 7. What was not built
DINOv2 patch features, SAM-3 segmentation and a VLM tie-breaker are plug points in the design but are not
implemented: no GPU, and nothing to validate them on beyond five photos. The CPU path is complete without them.
