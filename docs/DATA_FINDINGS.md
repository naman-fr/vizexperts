# What the provided data actually contains

Everything here was measured on `AI_sample_CAD/` (case 1) and `AI_sample_CAD/TestCase2/` (case 2).
`cadcheck inspect --case <dir>` reproduces the part table.

## File names

| Assignment text | Delivered file | Notes |
|---|---|---|
| `<>_Real.jpeg` | `BG_00.png`, `BG_00_TestImage{,2,3}.png` | RGBA with alpha always 255; read as RGB |
| `<>_CAD.png` | `FG_00.png` | CAD render on a black background |
| `<>_Mask.png` | `Mask_00_00.bmp` | RGB24; stencil id in the **R** channel, G = B = 0 everywhere |
| `<>_PartNamesToPixelMap.json` | `0000.json` | `{"<key>": [{NodeId, Name, StencilValue}, ...]}` |

The JSON key in case 2 is `0000_00.bmp` while the file is `Mask_00_00.bmp`, so the adapter never uses the key
to find files. Case 1 is 4032×3024 (12.2 MP), case 2 is 2902×2176 (6.3 MP).

## Most listed parts cannot be seen

Both part lists have 32 entries. After mask cleaning:

| | visible | not visible from this view |
|---|---|---|
| case 1 | 14 (housing + 13 parts) | 18 |
| case 2 | 8 (housing, side cover + 6 parts) | 24 |

A part with no stable pixels in the mask is hidden from this camera pose. It can be neither present nor absent,
so it gets its own verdict, `NOT_VISIBLE_IN_VIEW`, and is never highlighted.

## The mask has anti-aliasing contamination

Pixels on the border between two labels carry blended stencil values; a 0/2 border becomes label 1. In case 1,
label 1 (`side_cover`) has 4,333 px whose bounding box equals the whole housing, label 6 (`large_washer_5`) has a
raw bounding box 1,529 px wide although the washer is 233×157 px, and 14 labels have 18 to 700 scattered
pixels. A per-label opening (≈7 px kernel at 4032 px width) plus a connected-component area filter (≈305 px at
12 MP) removes all of it; both parameters scale with the image size.

## Part names are not reliable

In case 1, ids 22 to 26 are called `hex nut style 1 ...` but are the five bolt heads on the front plate, id 32
(same name pattern) is a small bolt inside the housing, ids 6 to 10 are the washers under the heads, and id 16
`M8_nuts_3` is a nut on that inner bolt. Case 2 names its parts `Bolts_M8_*`, `Side cover-1`, `Box`. The housing
is stencil 2 in case 1 and stencil 32 in case 2. CADCheck therefore classifies parts by silhouette shape:

| class | rule (configs/default.yaml) | case 1 | case 2 |
|---|---|---|---|
| anchor | area > 3 % of the image | 2 | 2, 32 |
| washer | solidity < 0.65 (ring or crescent) | 6-10 | - |
| side_fastener | ellipse axis ratio < 0.35 | 27 | 15, 19 |
| bolt_head | solidity ≥ 0.85, circularity ≥ 0.75, axis ratio ≥ 0.75 | 22-26 | 28-31 |
| small_fastener | anything else | 16, 32 | - |

## Photo versus CAD render

The render is dark teal (case 2: a pink cover plate) on black; the photo shows grey paint, polished bolts with
embossed markings and a patterned bedsheet. Comparing pixels between the two is meaningless. Geometry is close
but not exact: at the identity transform, mask outlines land 20 to 70 px from the real parts in case 1, with
different offsets for different parts (the parts sit on different planes), and within about 10 to 30 px in
case 2.

## What the TestImages are

They are copies of `BG_00.png` with one local edit each (found by pixel-differencing):

| file | changed pixels | edit box (x, y, w, h) | what changed | truth |
|---|---|---|---|---|
| `BG_00_TestImage.png` | 0.64 % | 2576, 864, 400×288 | top-right bolt 24 and washer 10 painted over | 24, 10 absent |
| `BG_00_TestImage2.png` | 0.77 % | 2584, 829, 440×370 | bolt 24 and washer 10 moved and rotated | present, displaced |
| `BG_00_TestImage3.png` | 0.26 % | 1424, 948, 222×217 | top-left bolt head 25 replaced by noisy texture | 25 absent; washer 7 partly affected (ambiguous) |

Case 2's `BG_00.png` is a real defect: the two top cover-plate bolts (30, 31) are missing and their empty holes
are visible.

So the dataset holds **5 truly absent parts** in total. Any accuracy figure computed on it has a very wide
confidence interval; the benchmark reports the intervals.
