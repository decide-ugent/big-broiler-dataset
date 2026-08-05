# Big Broiler Dataset

A large-scale video dataset of broiler chickens, combining tracked bounding
boxes with fine-grained behaviour annotations across three experimental setups.

<img src="visualisations/big_broiler_vis.webp" alt="Big Broiler dataset preview with tracked birds and behaviour labels" width="700" />

If you use this dataset, please cite [Cardoen et al., CV4Animals 2025](#citation)
([PDF](https://biblio.ugent.be/publication/01K47TCM11DQFAY9ECSWKKV7C6/file/01K47TEMS4W9984XERQWHDHJHF.pdf)).
A follow-up benchmark paper is still under review.
This code and dataset are released under the [AGPL-3.0 license](LICENSE).

## 📊 Dataset Overview

- 3,560 tracks spanning 898,607 frames
- Nearly 7 million frame-wise activity annotations
- 102 videos with detailed annotations
- Broilers aged 10 to 40 days
- 23 behaviours plus 4 postural states and an `Out_of_sight` observation constraint
- Three experimental setups:
  - Setup 1: medium-scale pen (9×4 m)
  - Setup 2: small-scale, angled view
  - Setup 3: small-scale, overhead view
- A 10-clip holdout set (`video_id` 092–101) labelled by three concurrent
  annotators, used to measure inter-annotator agreement.


<img src="visualisations/activity_and_area_statistics.png" alt="Activity counts and mean bbox width by age" width="400" />

*Above:* total activity annotations (left) and mean bounding-box width in pixels (right), both stratified by age range. Coverage grows with bird age, and mean bounding-box width tracks growth in the frame (birds get larger as they age).

<img src="visualisations/activity_distribution.png" alt="Activity duration distribution" width="700" />

*Above:* total labelled duration per activity (top, log scale) and average segment duration (bottom). Blue = postural states; orange = other actions. The labelled repertoire is long-tailed: a few postural and maintenance behaviours dominate total duration, while many fine-grained actions are rare and short.

## Download and Visualize

### Dataset download

The labelled release (~32.5 GB) is available at:

https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip

Clone this repository, then download and unzip next to it so the data lands as a
sibling `big-broiler/` folder (the layout expected by `config.py`):

```text
parent/
├── big-broiler-dataset/   # this repository
└── big-broiler/           # from the zip: annotations/, videos/, dataset_manifest.csv
```

```bash
# from the parent directory that contains big-broiler-dataset/
wget https://datasets.ilabt.imec.be/broilertracking/big-broiler_v1.zip
unzip big-broiler_v1.zip
# creates ./big-broiler/ with annotations/, videos/, and dataset_manifest.csv
```

Override the data location with the `BIG_BROILER_DATA` environment variable or
per-script CLI flags if you place it elsewhere.

### Unlabelled data download (optional)

Four additional parts (~20 GB each, ~80 GB total) are on the same host, e.g.
https://datasets.ilabt.imec.be/broilertracking/big-broiler-unlabelled_v1_p1.zip
(and `_p2` … `_p4`): 223 videos × 10 min, ages 15–43 days. Filenames use
`VIDEOID_HOUR_AGE` (e.g. `001_15_15.mp4`), where `HOUR` is the clock hour the
recording started (the clip then runs for those 10 minutes).

> **Note:** some clips may also appear in the labelled release.

### Install

```bash
cd big-broiler-dataset
pip install -r requirements.txt
```

### Visualize

```bash
python visualize_dataset.py                         # 4K display (default)
python visualize_dataset.py --resolution 1080p      # 1080p display
python visualize_dataset.py --video-id 97
```

Overlays bounding boxes and labels. Video is **upscaled first** (`--resolution 1080p` or `4k`, default **4k**), then bboxes/labels and the legend are drawn at that resolution for a crisp display. Playback targets **25 fps** (all frames); the panel also shows the **actual shown FPS**, which can drop on dense clips.

**Playlist order:** holdout clips (092–101) first, then by annotation density, then length. Use the transport buttons (`<< Prev  P`, `Pause/Play  Space`, `Next  N >>`), or `n`/`p`/`Space` — all within **one window**.

| Key / control | Action |
|---|---|
| Frame trackbar | Seek within the current clip |
| `<< Prev  P` / `Next  N >>` | Previous / next clip |
| `Pause/Play  Space` | Pause / resume |
| Click chips | Toggle bboxes, labels, track IDs; label source on holdout |
| `Space` | Pause / resume |
| `n` / `p` | Next / previous clip |
| `+` / `-` | Faster / slower playback |
| `g` / `1` / `2` / `3` | Label source: ground / annotator 1–3 (holdout) |
| `b` | Skip +500 frames |
| `q` | Quit |

## Repository layout

```text
big-broiler-dataset/
├── config.py              # data paths, debug clip, dataset constants
├── filename_utils.py      # 7-token stem parser + manifest loader
├── visualize_dataset.py   # interactive OpenCV viewer
├── visualisations/        # overview figures used in this README
├── statistics/            # dataset statistics figures + tables
├── iaa/                   # inter-annotator agreement heatmap
├── preprocessing/         # 10-step pipeline, run_debug_pipeline.py, split JSONs
└── outputs/               # generated figures/tables (gitignored)
```

The dataset itself lives in a sibling `../big-broiler/` folder:

```text
big-broiler/
├── annotations/           # one CSV per clip (102 files)
├── videos/                # one MP4 per clip (same stems)
└── dataset_manifest.csv   # parsed naming scheme + probe stats per clip
```

## Filename naming scheme

CSV/MP4 pairs share a 7-token, zero-padded stem:

```
{video_id}_{setup_id}_{age}_{width}_{num_tracks}_{way_of_tracking}_{duration_min_bucket}
```

Example: `051_2_29_1920_014_1_05`.

| Token | Example | Meaning |
|---|---|---|
| `video_id` | `051` | Clip index 0–101 (3-digit zero-padded) |
| `setup_id` | `2` | Experimental setup (1, 2, or 3) |
| `age` | `29` | Broiler age in days |
| `width` | `1920` | Original video width in px (`2688`→1520 h; `1920`/`1910`→1080 h) |
| `num_tracks` | `014` | Number of distinct annotated tracks |
| `way_of_tracking` | `1` | `0` = automated SORT + curation; `1` = manual CVAT |
| `duration_min_bucket` | `05` | Clip length bucket: `01`, `05`, or `10` minutes |

Derived fields (durations, frame counts, annotation coverage) are not in the
filename — read them from `dataset_manifest.csv` in the sibling `big-broiler`
release folder, which has one row per stem (`video_duration_sec`,
`unique_frames`, `video_nb_frames`, `total_csv_rows`, `coverage_pct`, …).

## Annotation format

Every CSV has one row per `(frame, track, bbox)` with these columns:

```
frame, track, x1, y1, x2, y2,
actions_annotator_1, postures_annotator_1,
actions_annotator_2, postures_annotator_2,   # populated on the holdout set
actions_annotator_3, postures_annotator_3,   # populated on the holdout set
actions_ground, postures_ground
```

- Bounding-box coordinates `x1, y1, x2, y2` are **normalized to `[0, 1]`**.
- `actions_ground` / `postures_ground` are the released labels; statistics,
  visualization, and preprocessing read these directly.
- `*_annotator_*` columns exist in every file but are normally ignored. Column
  order can vary between files, so always access columns by name. Most clips
  (000–091) have only one or two annotators with non-empty values; the holdout
  clips (092–101) have all three populated and form the IAA set.

## Reproduce statistics

```bash
python -m statistics.main stats          # activity / area figures -> outputs/
python -m statistics.main overall_stats  # console summary + LaTeX .tex + per-setup HTML
```

`stats` builds `outputs/statistics_per_video.pkl`; delete it to rebuild from CSVs.
The overview copies of the activity/area and activity-distribution figures live
in [`visualisations/`](visualisations/).

## Reproduce the IAA heatmap

```bash
python -m iaa.inter_annotator_agreement
```

Compares `actions_annotator_1/2/3` against each other and against `actions_ground`
on the holdout clips (092–101), writing
`outputs/aggregated_action_combined_annotators_ground.png`. This measures
agreement between annotators; it does not construct ground truth (the ground
columns already exist in the CSVs).

### Per-activity confusion heatmaps

```bash
python -m iaa.activity_confusion
```

For each annotator vs `actions_ground`, pools segment-level TP/FP/FN confusion
(greedy IoU ≥ 0.25 matching, per-track) across the holdout clips and writes
column-normalized Viridis heatmaps to `outputs/`
(`activity_annotator1/2/3_vs_ground.png` plus `activity_annotators_mean_vs_ground.png`).
`Running` is relabeled to `locomotion` before pooling, matching the original figures.

Mean agreement across the three holdout annotators (segment F1 at IoU ≥ 0.25)
shows which behaviours are consistently labelled and which remain ambiguous:

![Mean annotator vs ground confusion (F1@25)](visualisations/activity_annotators_mean_vs_ground.png)

*Above:* column-normalized mean confusion of annotators vs `actions_ground` on
the holdout set. Bright diagonal cells = high agreement; off-diagonal mass and
the “(no pred match)” row highlight harder / rarer behaviours.

## Preprocessing pipeline

Ten steps under `preprocessing/` turn the videos + annotations into the
training-ready Temporal Action Segmentation (TAS) and Temporal Action Detection
(TAD) datasets:

```text
step_1  → extract frames (ffmpeg, 25 fps)
step_2  → cropped per-track videos
step_3  → per-track-segment labels (actions_ground -> activity)
step_4  → per-activity segments
step_5  → equal-length TAD segments
step_6  → per-track activity counts JSON
step_7  → train/val/test track-id JSONs (optional; see splits below)
step_8  → TAD split sample lists (reads *_v1.json)
step_9  → equal-length TAS segments with frame labels
step_10 → physical train/val/test split (reads *_v1.json)
```

Heavy intermediate artifacts are written outside the repo (default
`../big-broiler-processed/`, override with `BIG_BROILER_PROCESSED`).

### Debug on a single clip

Smoke-test the pipeline on one video (default clip `051_2_29_1920_014_1_05`):

```bash
python preprocessing/run_debug_pipeline.py --debug
python preprocessing/run_debug_pipeline.py --debug --steps 3-5 --dry-run
```

Use `--video-stem STEM` for another clip, or `--isolated-output` to write under
`../big-broiler-processed/_debug_<stem>/`. Step 7 is skipped by default so the
canonical split is preserved; pass `--include-step-7` only if you intentionally
want to regenerate splits from the (partial) debug activity counts.

Every individual step also accepts `--debug` / `--video-stem`:

```bash
python preprocessing/step_1_extract_frames_from_videos.py --debug
```

### Train/val/test splits

Step 7 is what produced the track-id split JSONs. The release ships the
canonical copies as `preprocessing/TAS_{train,val,test}_track_ids_v1.json`;
steps 8 and 10 read these. To keep that same split, **do not re-run step 7**
(the debug orchestrator already skips it). Re-running step 7 writes non-`_v1`
filenames so the canonical files are never overwritten.

> **TODO:** a `preds vs ground_reduced` 1×2 segment heatmap
> (`action_vs_ground_reduced_segment_iou25_1x2.png`) is not reproducible from the
> release CSVs because it needs model prediction labels, which are not part of
> this dataset.

## 🐔 Ethogram

Ethogram of broiler chicken behaviors applied during dataset annotation (from the benchmark paper). The top four rows are postural states; the last row is an observation constraint when birds are partially or fully obstructed.

| # | Activity | Description |
|---|----------|-------------|
| 1 | Locomotion | The bird moves by walking. |
| 2 | Standing | The bird is standing with its abdomen not touching the litter or ground, either motionless or simultaneously engaging in another behavior such as drinking or eating. |
| 3 | Sitting | The bird is sitting or lying recumbent on the floor. |
| 4 | Lying | The bird's main body is in contact with the ground, either lying on its chest or side (sternal or lateral recumbence). The head may or may not touch the ground, and the eyes may be open or closed. |
| | | |
| 5 | Eat | The bird pecks downward into the feeder with its beak inside the feeder, while standing or sitting. |
| 6 | Drink | The bird raises its head toward the drinker and either attempts to or successfully contacts the drinker with its beak, while standing or sitting. |
| 7 | Explor_Forag | The bird repeatedly uses its beak to disturb or manipulate the substrate (visible or not), often scratching the ground with both legs, followed or not by one or two steps backward. |
| 8 | Inactive | The broiler is stationary with eyes open, either standing, lying or sitting. The head may rest against the chest, litter, or another bird, or be held up. |
| 9 | Swallowing | The bird displays a movement in the lower part of the neck, indicative of swallowing. |
| 10 | Short_Leg_Move | The bird moves its legs briefly usually when transitioning between behaviors or when adjusting its position. |
| 11 | Sleeping | The broiler is motionless with eyes closed. |
| 12 | Preening | All behaviors associated with cleaning and maintaining the bird's body surface using the beak. This includes moving the beak along the plumage, arranging feathers, and self-manipulation of feathers while standing, sitting or lying. |
| 13 | Panting | The bird breathes with its beak open. |
| 14 | Feather_Pecking | The bird uses its beak to peck or manipulate the feathers of a conspecific. |
| 15 | Stretching | The bird stretches one wing and one leg on the same side of its body. Stretching can involve either the leg or the wing, usually directed backward while standing. |
| 16 | Dust_Bathing | The bird tosses litter onto its back and wings by ruffling and shaking its feathers. While lying with fluffed feathers, the bird rapidly lifts its wings up and down multiple times, scooping loose substrate into its feathers. |
| 17 | Scratching | The bird scratches its head using one foot. |
| 18 | Defecating | The bird briefly raises both wings simultaneously while releasing feces. |
| 19 | Flapping | The bird is in an upright position, repeatedly extending and flapping both wings. The behavior includes bilateral wing movements, often with the breast protruded and a vertically extended posture. |
| 20 | Shaking | Rapid, brief movement, turning it from left to right. |
| 21 | Disturbance | Sudden body contact or not from another bird that causes the bird to lose balance and cease its initial behavior. |
| 22 | Sneezing | Brief, forceful expulsion behavior characterized by rapid head flexion followed by extension, accompanied by momentary eye closure. |
| 23 | Neg_interact | Confrontational interaction between individuals involving mutual postural elevation and direct facing orientation. |
| 24 | Fluffy_Feathers | Elevation of plumage away from the body surface creating an expanded body contour. |
| 25 | Yawn | Wide mandibular opening with coordinated extension of neck musculature, often accompanied by brief immobility and appearing as a stretching or tension-release behavior. |
| 26 | Head_Shaking | Rhythmic lateral oscillation of the head and cervical region, performed in rapid succession. |
| 27 | Play | Spontaneous social interactions involving running pursuit behaviors between individuals, characterized by absence of aggressive intent or agonistic escalation. |
| | | |
| 28 | Out_of_sight | The bird is partially or completely obstructed from view. |

## Citation

Dataset paper (CV4Animals 2025):
[Big Broiler: A Temporal Action Segmentation and Tracking Dataset (PDF)](https://biblio.ugent.be/publication/01K47TCM11DQFAY9ECSWKKV7C6/file/01K47TEMS4W9984XERQWHDHJHF.pdf).
A follow-up benchmark paper is still under review.

```bibtex
@inproceedings{01K47TCM11DQFAY9ECSWKKV7C6,
  author       = {{Cardoen, Thorsten and Soster de Carvalho, Patricia and Lopes Carvalho, Camila and Antonissen, Gunther and Tuyttens, Frank and Leroux, Sam and Simoens, Pieter}},
  booktitle    = {{CV4Animals : Computer Vision for Animal Behavior Tracking and Modeling, in conjunction with Computer Vision and Pattern Recognition 2025, Proceedings}},
  language     = {{eng}},
  location     = {{Nashville, TN, USA}},
  pages        = {{7}},
  title        = {{Big broiler : a temporal action segmentation and tracking dataset}},
  url          = {{https://www.cv4animals.com/}},
  year         = {{2025}},
}
```
