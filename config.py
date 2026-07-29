"""Central configuration: data paths, debug clip, and dataset constants.

All paths default to the sibling ``../big-broiler/`` release folder and can be
overridden with the ``BIG_BROILER_DATA`` environment variable or per-script CLI
flags. Heavy intermediate outputs (frames, cropped clips, TAS/TAD datasets) are
written outside the repo via the preprocessing CLIs.
"""

import os

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Sibling release folder: annotations/, videos/, dataset_manifest.csv
DATA_ROOT = os.environ.get(
    "BIG_BROILER_DATA", os.path.join(REPO_ROOT, "..", "big-broiler")
)
ANNOTATIONS_DIR = os.path.join(DATA_ROOT, "annotations")
VIDEOS_DIR = os.path.join(DATA_ROOT, "videos")
MANIFEST_PATH = os.path.join(DATA_ROOT, "dataset_manifest.csv")

# Figures and tables produced by statistics/ and iaa/ (gitignored).
OUTPUTS_DIR = os.path.join(REPO_ROOT, "outputs")

# Heavy preprocessing artifacts (frames, cropped clips, TAS/TAD datasets) live
# outside the repo. Override with BIG_BROILER_PROCESSED or per-step CLI flags.
PROCESSED_ROOT = os.environ.get(
    "BIG_BROILER_PROCESSED", os.path.join(REPO_ROOT, "..", "big-broiler-processed")
)
FRAMES_DIR = os.path.join(PROCESSED_ROOT, "frames")
TAS_DATASET_DIR = os.path.join(PROCESSED_ROOT, "TAS_DATASET_320_20P")

# Single clip used by every preprocessing step when run with --debug.
DEBUG_VIDEO_STEM = "051_2_29_1920_014_1_05"

# Holdout clips with three concurrent annotators (the IAA set).
HOLDOUT_VIDEO_ID_MIN = 92
HOLDOUT_VIDEO_ID_MAX = 101

# Annotation frame rate (videos are extracted / labelled at 25 fps).
FPS = 25
