# CADCheck

[![ci](https://github.com/naman-fr/vizexperts/actions/workflows/ci.yml/badge.svg)](https://github.com/naman-fr/vizexperts/actions/workflows/ci.yml)

Checks a photo of an assembled product against its CAD: for every part in the CAD part list it says whether the
part is **present**, **absent**, **uncertain**, or **not visible from this camera view**, and draws the result on
both the photo and the CAD render.

Runs on CPU in about 3 s for a 12 MP photo, with no network access and no GPU.

This repository solves **Problem 1: is every part present?** A design note on extending it to position and size
checks is in [docs/ARCHITECTURE_P2.md](docs/ARCHITECTURE_P2.md).

![Case 2: CAD render (left) and photo (right). The two missing top bolts are filled red, present bolts outlined green](docs/images/case2_side_by_side.jpg)

*Case 2: the two top cover bolts (30, 31) are missing in the photo and are marked red on both the CAD render and
the photo; the bolts that are there are outlined green. 24 of the 32 listed parts are hidden from this camera and
are reported as not visible instead of being guessed.*

**At a glance** (5 provided photos, 5 truly missing parts): 4 found, 1 flagged for review, **0 wrong calls**
(no present part called missing, no missing part called present), about 3 s per 12 MP photo on CPU.
Same result when calibrated on one assembly and tested on the other.

<details><summary>Case 1, TestImage 1: bolt 24 painted over and found (red)</summary>

![Case 1 TestImage 1 highlight](docs/images/case1_testimage1.jpg)

</details>

## Quickstart

```bash
pip install -e .                    # Python 3.10+
# put the assignment data at data/AI_sample_CAD (git-ignored)
cadcheck run --case data/AI_sample_CAD --out out
```

`cadcheck run --case data/AI_sample_CAD/TestCase2 --out out` does case 2. Other commands:

| command | what it does |
|---|---|
| `cadcheck inspect --case DIR` | list discovered files, every part, its cleaned pixel count, class and visibility |
| `cadcheck run --mask M --json J --real R [--cad C] --out O` | same as `--case`, with explicit files |
| `cadcheck run ... --rules` | use the prototype's hand-set rules instead of the calibrated model |
| `cadcheck calibrate --case DIR [--case DIR ...]` | fit the decision model on synthetic defects, write `configs/calibration.json` |
| `cadcheck benchmark --case DIR --case DIR` | leave-one-assembly-out evaluation, writes `runs/benchmark/` |
| `uvicorn cadcheck.api:app` | HTTP API, `POST /verify` with the four files (needs `pip install -e ".[api]"`) |

Docker (CPU): `docker build -t cadcheck . && docker run -v $PWD/data:/data -v $PWD/out:/out cadcheck run --case /data/AI_sample_CAD --out /out`.
The Dockerfile is written but has not been built yet.

## Outputs (per photo)

| file | content |
|---|---|
| `<tag>_real_highlight.jpg` | photo; green outline = present, red outline + red fill = absent, amber = uncertain |
| `<tag>_cad_highlight.jpg` | CAD render with the same colours, so you can see where a missing part should be |
| `<tag>_side_by_side.jpg` | both, side by side |
| `<tag>_report.html` | self-contained report: per-part CAD/photo crops, evidence, P(absent), hidden parts, registration log |
| `<tag>_report.json` | machine-readable report (schema in `src/cadcheck/io/schema.py`) |
| `<tag>_summary.txt` | one line per part |

Hidden parts are not drawn; the legend strip says how many there are.

## How it works

```mermaid
flowchart LR
  A[photo, CAD render,<br/>stencil mask, part list] --> B[S0 ingest<br/>find files, checks]
  B --> C[S1 clean mask<br/>remove edge slivers,<br/>hidden parts, shape classes]
  C --> D[S2 register<br/>housing chamfer, ECC,<br/>part constellation]
  D --> E[S3 evidence per part<br/>edge fit, brightness,<br/>texture]
  E --> F[S4 calibrated model<br/>P absent + abstention]
  F --> G[S6 overlays, JSON, HTML]
```

1. **Ingest.** Files are found by pattern (`*Mask*`, `*.json`, `BG_*`/`*Real*`, `FG_*`/`*CAD*`) because the
   delivered names differ from the assignment text. Stencil ids are read from the mask's red channel.
2. **Clean the mask.** Border pixels between two labels carry blended ids, which creates fake parts. A per-label
   opening and an area filter remove them. A part with nothing left is `NOT_VISIBLE_IN_VIEW`: it is hidden from
   this camera and is never called absent. Parts are classed (washer, bolt head, side fastener, small fastener,
   housing) **by silhouette shape**, because the names in the part list are unreliable.
3. **Register.** The mask is 20 to 70 px off the real parts in case 1. Three stages (housing outline chamfer,
   translation ECC, a similarity fit to per-part snaps) each have to improve the parts' edge fit by a margin or
   they are rejected and logged.
4. **Evidence.** Per part, around its expected place: how well its outline matches photo edges (with a small
   local search), how bright it is against a surrounding ring (whole part and its centre), and how textured it is. CAD and photo pixels are
   never compared directly; their colours and materials have nothing in common.
5. **Decide.** A logistic model per part class gives P(absent). Two thresholds from conformal calibration on
   synthetic defects give `ABSENT` above, `PRESENT` below, and `UNCERTAIN` in between. Parts of a class the model
   never saw, or with evidence unlike anything in calibration, are `UNCERTAIN`.

Details and the reasons behind each choice: [docs/DECISIONS.md](docs/DECISIONS.md). What the data really
contains (names, hidden parts, the edits in the TestImages): [docs/DATA_FINDINGS.md](docs/DATA_FINDINGS.md).

## Results on the provided photos

The dataset has five truly missing parts: 24 and 10 in TestImage 1, 25 in TestImage 3, and 30 and 31 in case 2.
That is far too few to measure accuracy; treat everything below as a smoke test, with intervals to match.

Default model (calibrated on synthetic defects, no hand-set thresholds). P = present, **A** = absent, U = uncertain:

| photo | truth | CADCheck verdicts |
|---|---|---|
| case 1 `BG_00` | all present | heads 22-25 P, washers 6-10 P; 26, 27, 16, 32 U |
| case 1 `TestImage` | 24, 10 missing | **24 A**, 10 U; all others P or U |
| case 1 `TestImage2` | 24, 10 moved, not missing | 24 P, 10 P |
| case 1 `TestImage3` | 25 missing (washer 7 partly) | **25 A**, 7 U |
| case 2 `BG_00` | 30, 31 missing | **30 A, 31 A**; 28, 29, 15, 19 P |
| hidden parts | 18 (case 1), 24 (case 2) | 18 / 24 `NOT_VISIBLE_IN_VIEW`, never judged |

4 of the 5 missing parts are found. The fifth (washer 10, painted over together with its bolt) is sent to a person
as `UNCERTAIN` because its evidence is outside anything seen in calibration. **No present part is called absent and
no absent part is called present** in any photo.

**Leave-one-assembly-out** (`cadcheck benchmark`: calibrate on synthetic defects from one case only, test on the
other case's photos; 57 judged parts, 5 absent):

| decision model | caught | missing part called present | false alarms | uncertain |
|---|---|---|---|---|
| calibrated on the other assembly | 4 | 0 | 0 | 33 |
| calibrated on the same assembly | 4 | 0 | 0 | 23 |
| prototype rules (thresholds hand-set on these photos) | 5 | 0 | 0 | 15 |

The rules look best, but only because they were tuned on these exact photos. The calibrated model reaches 4 of 5
on an assembly it never saw, with no wrong calls; it pays for that with more `UNCERTAIN` parts on classes it has
little data for (washers, small fasteners). Registration on or off does not change the verdicts here (the local
search absorbs the offsets); it fixes the overlays and protects photos that are further off.

How the calibrated model got from 2 to 4 of 5: a centre-versus-ring brightness cue (a bolt head is brightest in its
middle; an empty hole is not), and dropping inpainted "removals" from the synthetic defects, which filled the hole
with the bright washer around it and taught the model that a bright centre means nothing. I made the second change
after looking at the misses, so the benchmark is not fully blind; see docs/DECISIONS.md.

**Runtime** (laptop CPU, end to end including loading the 48 MB mask and writing every output): 3.0 s for a 12 MP
photo, 2.2 s for 6 MP.

## Limitations

* Five real defects. All numbers above have intervals spanning most of [0, 1].
* Small fasteners, the side bolt and one bolt head (26, the darkest and most shadowed) stay `UNCERTAIN`; there are
  only one or two parts of those classes per assembly to calibrate on.
* Moved parts (TestImage 2) are not flagged. The displaced bolt still fits edges near its expected place, and a
  wide search locks onto neighbouring bolts and bedsheet texture. Placement residuals are reported per part but the
  `MISPLACED` flag is off by default. This needs instance segmentation (Problem 2 design).
* Registration is 2-D. Parts on different planes keep a residual of about 15 px in case 1.
* No learned features: the DINOv2, SAM-3 and VLM stages in the design are not implemented (no GPU, and nothing to
  validate them on).
* The Docker image has not been built and run.

## What I would do next

1. Get a known-good photo per product and calibrate on synthetic defects from it (same-assembly protocol).
2. Add an instance segmenter (SAM-3 prompted with the expected box and a sibling exemplar) for per-part masks:
   this fixes washers, moved parts and gives sizes for Problem 2.
3. Add DINOv2 patch distances to sibling parts as a learned cue and re-run the ablation.
4. Collect at least 20 labelled real assemblies to replace the synthetic-only calibration estimate.
5. Pose from fiducials or CAD templates, then the tolerance engine and view planner in ARCHITECTURE_P2.md.

## Open questions for VizExperts

Is a known-good photo available per product? Are camera intrinsics or CAD meshes available, not only stencil
masks? What tolerances apply per part? Fixed inspection station or handheld/AR capture? What does a false alarm
cost compared with a missed part?

## Development

```bash
pip install -e ".[dev]"
make lint        # ruff + mypy --strict
make test        # pytest with coverage; dataset tests skip when data/ is absent
```

Every threshold lives in `configs/default.yaml` or the generated `configs/calibration.json`.

```
configs/        default.yaml, part_classes.yaml, calibration.json, eval_labels.yaml
src/cadcheck/   io/ mask/ align/ evidence/ decide/ render/ eval/  cli.py api.py pipeline.py
tests/          unit tests, acceptance table on the provided photos, registration recovery
docs/           DATA_FINDINGS.md, DECISIONS.md, ARCHITECTURE_P2.md
```
