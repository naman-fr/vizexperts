# CADCheck

Checks a photo of an assembled product against its CAD: for every part in the CAD part list it says whether the
part is **present**, **absent**, **uncertain**, or **not visible from this camera view**, and draws the result on
both the photo and the CAD render.

Runs on CPU in about 3 s for a 12 MP photo, with no network access and no GPU.

* Problem 1 (presence): implemented here.
* Problem 2 (position and size): design in [docs/ARCHITECTURE_P2.md](docs/ARCHITECTURE_P2.md).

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
| `cadcheck run ... --rules` | use the hand-set rule fallback instead of the calibrated model |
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
   local search), how bright it is against a surrounding ring, and how textured it is. CAD and photo pixels are
   never compared directly; their colours and materials have nothing in common.
5. **Decide.** A logistic model per part class gives P(absent). Two thresholds from conformal calibration on
   synthetic defects give `ABSENT` above, `PRESENT` below, and `UNCERTAIN` in between. Parts of a class the model
   never saw, or with evidence unlike anything in calibration, are `UNCERTAIN`.

Details and the reasons behind each choice: [docs/DECISIONS.md](docs/DECISIONS.md). What the data really
contains (names, hidden parts, the edits in the TestImages): [docs/DATA_FINDINGS.md](docs/DATA_FINDINGS.md).

## Results on the provided photos

The dataset has five truly missing parts: 24 and 10 in TestImage 1, 25 in TestImage 3, and 30 and 31 in case 2.
That is far too few to measure accuracy; treat everything below as a smoke test.

Verdicts on the visible parts that matter (P = present, **A** = absent, U = uncertain):

| photo | truth | calibrated model (default) | hand-set rules (`--rules`) |
|---|---|---|---|
| case 1 `BG_00` | all present | heads 22-26 P; washers 9, 10 P, 6-8 U; 16, 32 U; 27 P | 22-26, 27, 32 P; 9, 10 P; 6-8, 16 U |
| case 1 `TestImage` | 24, 10 absent | **24 A**, 10 U | **24 A, 10 A** |
| case 1 `TestImage2` | 24, 10 moved, not missing | 24, 10 P | 24, 10 P |
| case 1 `TestImage3` | 25 absent (7 partly) | **25 A**, 7 U | **25 A**, 7 A |
| case 2 `BG_00` | 30, 31 absent | 30 U, 31 U; 28, 29, 15, 19 P | **30 A, 31 A**; 28, 29, 15, 19 P |
| not visible from the view | 18 (case 1), 24 (case 2) | 18 / 24 | 18 / 24 |

Neither decision model makes a confidently wrong call on these photos: no present part is called absent, and no
absent part is called present. The rules find all five missing parts, but **their thresholds were set by hand on
these same five photos**, so that is not evidence they generalise. The calibrated model contains no hand-set
thresholds; it finds two of the five and sends the other three to a person as `UNCERTAIN`.

**Leave-one-assembly-out** (calibrate on synthetic defects from one case, test on the other case's photos;
`cadcheck benchmark`, 57 judged parts, 5 absent, 95 % bootstrap intervals):

| variant | caught (TP) | called present while absent (FN) | false alarms (FP) | uncertain |
|---|---|---|---|---|
| hand-set rules (tuned on these photos) | 5 | 0 | 0 | 15 |
| calibrated on the other assembly | 2 | 0 | 0 | 39 |
| calibrated on the same assembly (optimistic) | 4 | 0 | 0 | 30 |

Calibrating on the *other* assembly is the honest number and it is weak: the two assemblies share only bolt heads
as a well-populated class, so most parts end up `UNCERTAIN`. In practice CADCheck should be calibrated on
synthetic defects from a known-good photo of the same product, which is the third row. Registration on or off
made no difference to the verdicts (the local search already absorbs the offsets); it matters for overlays and
for photos that are further off.

**Runtime** (Windows laptop CPU, end to end including loading the 48 MB mask and writing every output):
3.0 s for a 12 MP photo, 2.2 s for 6 MP. The analysis itself takes 1.4 s and 0.9 s.

## Limitations

* Five real defects. All numbers above have intervals spanning most of [0, 1].
* Washers and small fasteners are mostly `UNCERTAIN`: their edge and brightness cues overlap between present and
  absent, and there are only two washers and one small fastener per assembly to calibrate on.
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
