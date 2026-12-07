# Problem 2: verifying position and size against CAD

Problem 1 asks *is the part there?* Problem 2 asks *is it where the CAD says, and is it the right size?* That
needs metric geometry: a calibrated camera, an accurate pose of the whole assembly, per-part measurements with
an uncertainty, and a tolerance rule that turns them into a verdict. This document describes that system and how
the Problem-1 pipeline feeds it. Items marked **built** exist in this repository; the rest is design.

## 1. Lessons from the Problem-1 data that shape the design

* **Pose error is part-dependent.** After the best 2-D similarity, case-1 parts still disagree by about 15 px
  RMS, and bolt 22 sits 0.45 diameters from its expected place in every photo. The mask and photo differ by a
  perspective that a single 2-D transform cannot remove, because parts lie on different planes. Position checks
  need a 3-D pose, not image alignment.
* **Edge-based snapping cannot tell "moved" from "present".** In TestImage 2 the displaced bolt still produces a
  good edge fit within 0.1 diameters of its expected place, while a wide search finds false matches on sibling
  bolts and the bedsheet. Position must come from segmenting the actual part instance.
* **Most parts are hidden in a single view** (56 % and 75 %). Certifying an assembly needs a plan of views.
* **Five real defects exist.** Every learned component must be trainable from CAD-rendered synthetic data and a
  handful of real shots, with the training-free path kept as a safety net.

## 2. Pipeline

```mermaid
flowchart TB
  subgraph Capture
    C1[Calibrated camera<br/>intrinsics + distortion]
    C2[Optional depth<br/>stereo / ToF]
    C3[Fiducials on fixture<br/>AprilTag / ChArUco]
  end
  subgraph Twin[CAD digital twin]
    T1[Mesh + assembly graph<br/>mates, bolt-hole coaxiality]
    T2[Tolerance table<br/>position, size, orientation]
    T3[Visibility atlas<br/>visible px per part per view]
  end
  Capture --> P1[Assembly 6-DoF pose<br/>fiducial PnP, or CAD-template pose]
  Twin --> P1
  P1 --> P2[Render-and-compare refinement]
  P2 --> P3[Per-part measurement<br/>instance mask, hex/ellipse fit, depth]
  P3 --> P4[Metric deltas vs CAD<br/>+ uncertainty]
  T2 --> P5
  P4 --> P5[Tolerance engine<br/>guard-banded rule]
  T3 --> V[View planner]
  P5 --> R[OK / OUT_OF_TOL / INDETERMINATE]
  V -.next views.-> Capture
  R --> X[JSON + pose for AR overlay<br/>as-built twin state]
```

## 3. Camera and metric scale
One RGB view gives position only up to what the CAD pins down; millimetres need calibration. Calibrate
intrinsics and distortion with a ChArUco board (target reprojection RMS below 0.3 px), fix focus and exposure,
and put at least four coplanar fiducials on the fixture so the scale does not depend on the part being
inspected. At the part plane, mm per pixel = known CAD length / measured pixels. Example: the case-1 bolt heads
are about 190 px across at 12 MP; for an M10 head (16 mm across flats) that is about 0.085 mm/px, so one pixel of
edge error is about 0.09 mm before pose error. Out-of-plane checks (bolt protrusion, seating) need depth or a
second view; one RGB image cannot resolve them reliably.

## 4. Assembly pose
In order of preference:
1. **Fiducial PnP** when a fixture exists: deterministic and the most accurate.
2. **CAD-template pose without training** (for example FoundPose: DINOv2 features of the photo matched to
   features of CAD renders from hundreds of viewpoints, then PnP-RANSAC), or a model-based RGB-D tracker
   (FoundationPose) when depth is available.
3. **Render-and-compare refinement**: render the stencil at the current pose and maximise silhouette IoU and
   oriented-edge agreement with the photo over 6 DoF (robust Levenberg-Marquardt).

Gate: housing silhouette IoU ≥ 0.97 and reprojection RMS ≤ 2 px; otherwise mark the run `POSE_UNRELIABLE` and
report every part as `INDETERMINATE`. The 2-D registration in this repository (**built**: housing chamfer, ECC,
part-constellation similarity, each gated and logged) is the fallback when no mesh or calibration exists, and
its residuals are reported per part.

## 5. Part location
Re-render the stencil under the refined pose to get each part's *expected* footprint; this removes the shared
pose error that dominates the 2-D residuals today. Segment the *actual* instance with a promptable segmenter
(SAM-3 prompted with the expected box and an exemplar crop of a sibling part that was verified present), then
fit a hexagon to heads and an ellipse to washers and holes: centroid, orientation, across-flats or diameter.

* Location error = centroid(actual) - centroid(expected), converted to mm at the part plane.
* Orientation: hexagon phase modulo 60°. Rotation of a bolt about its own axis depends on torque and is ignored
  unless the tolerance table asks for it.
* Assembly constraints from the CAD graph: a bolt must be coaxial with its hole and seated on its washer. A
  displaced bolt that breaks coaxiality is flagged even when each part on its own looks plausible; this is the
  TestImage 2 failure, which edge evidence alone cannot catch (see DECISIONS.md §6).

## 6. Size
Measure from the segmented mask and correct for perspective using the pose: compare the part's measured and
projected CAD axes in the part's own plane, not raw pixel areas. Report `size_ratio = measured / expected` with
its uncertainty. This catches the wrong fastener size (M8 fitted where M10 is specified: ratio ≈ 0.8), the wrong
washer, and, with depth, a wrong thread length visible as protrusion.

## 7. Tolerance engine
Tolerances come from a per-part table (`tolerances.yaml`: position ±, size ±, orientation ±), ultimately from the
drawing's GD&T. The decision is guard-banded in the style of ISO 14253-1, with k = 2:

* `OK` if |measured - nominal| + k·u ≤ tol
* `OUT_OF_TOL` if |measured - nominal| - k·u > tol
* otherwise `INDETERMINATE`: re-measure from another view or send to a person.

`u` combines edge localisation (about 0.5 px), pose residual (from the refinement Jacobian), calibration
(mm/px error) and segmentation variance (std of the fitted centroid over five jittered prompts). A bare pass/fail
without `u` is never reported. This mirrors the Problem-1 abstention: the system says when it cannot decide.

## 8. Covering hidden parts
Render the stencil from candidate viewpoints (for example 24 azimuths × 3 elevations) to build a visibility atlas:
visible pixels per part per view. Pick the fewest views in which every part has at least `min_visible_px` (400 px
at 12 MP) by greedy set cover, and report coverage = verified parts / total parts, listing parts that no feasible
view can see (those need disassembly or an internal camera). Combine views per part conservatively: any confident
`ABSENT` or `OUT_OF_TOL` wins; `OK` needs positive evidence in at least one view.

## 9. Data and learning
Synthetic first: the CAD stencil renderer can produce removed, swapped-size, displaced, rotated and wrong-washer
variants composited onto real backgrounds, with labels for free (the Problem-1 generator, **built**, does the
2-D version of this for presence). Fine-tune a part detector (YOLO or RT-DETR) on synthetic data plus a few real
shots per class as an accelerator, keeping the training-free path as the labeller and safety net. Every human
override in the review UI becomes a labelled example; watch drift through the distribution of evidence values
and P(absent) per class.

## 10. Integration (VizExperts context)
Output the per-part JSON plus the assembly pose (4×4) so an AR client can anchor overlays: missing parts as red
ghosts at their CAD pose, displaced parts as arrows from CAD to measured position. Update the digital twin's
as-built state (status, last verified, view id). Pin CAD revision, camera calibration and model weights together;
a verdict is reproducible only if all three are versioned. Package as a container with an HTTP endpoint
(**built** for Problem 1: `POST /verify`). Run pose, evidence and decision at the edge; run segmentation and any
VLM adjudication in the cloud when bandwidth allows.

Latency targets: CPU path ≤ 15 s per 12 MP image (measured for Problem 1: about 3 s end to end including loading
a 48 MB mask and writing all outputs), GPU path ≤ 3 s, adjudication asynchronous.

## 11. Risks

| risk | effect | mitigation |
|---|---|---|
| glare on polished bolts | brightness and texture cues mislead | diffuse dome or polariser; multi-exposure; rely on segmentation |
| pose error larger than a part | every position verdict wrong | pose gate; `INDETERMINATE` instead of a guess |
| hidden parts | silent false "OK" | fourth verdict; view planner |
| CAD revision differs from the build | systematic false alarms | CAD version in every report; known-deviation list |
| cluttered background | registration locks onto texture | fixture backdrop; housing-only edges; gated stages (built) |
| model licences, GPU availability | blocks deployment | CPU path always works; check SAM/DINO licences before commercial use |

## 12. Roadmap and targets
* **2 weeks**: harden Problem 1 and recalibrate on at least 20 labelled assemblies.
* **3-4 weeks**: fiducial or CAD-template pose with render-and-compare; part location with uncertainty.
* **4 weeks**: tolerance engine, view planner, AR output contract.
* **Ongoing**: synthetic-data detector, active learning, drift monitoring.

Targets: absent-part recall ≥ 0.98 at ≤ 2 % false alarms per part, 95th-percentile position error ≤ half the
tolerance, `INDETERMINATE` ≤ 10 %, end to end ≤ 5 s.

## 13. Open questions for VizExperts
Is a known-good photo of each assembly available at inspection time? Are camera intrinsics or meshes (not just
stencil masks) available? What units and tolerances does the CAD carry per part? Is capture at a fixed station
(fiducials possible) or handheld/AR? How costly is a false alarm compared with a missed part?
