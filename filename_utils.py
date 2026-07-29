"""Parsing helpers for the 7-token dataset filename scheme and the manifest.

Stem layout (zero-padded, underscore-separated)::

    {video_id}_{setup_id}_{age}_{width}_{num_tracks}_{way_of_tracking}_{duration_min_bucket}

Example: ``051_2_29_1920_014_1_05``. Derived fields such as durations and frame
counts live in ``dataset_manifest.csv`` rather than in the filename.
"""

import os

import pandas as pd

import config

STEM_TOKEN_NAMES = (
    "video_id",
    "setup_id",
    "age",
    "width",
    "num_tracks",
    "way_of_tracking",
    "duration_min_bucket",
)

# Original capture width -> frame height.
WIDTH_TO_HEIGHT = {2688: 1520, 1920: 1080, 1910: 1080}


def height_from_width(width):
    """Frame height in pixels for a given original capture width."""
    height = WIDTH_TO_HEIGHT.get(int(width))
    if height is None:
        raise ValueError(f"Unknown video width {width!r}; expected one of {sorted(WIDTH_TO_HEIGHT)}")
    return height


def parse_stem(stem):
    """Parse a 7-token stem into a dict of typed fields.

    Returns keys: ``video_id``, ``setup_id``, ``age``, ``width``, ``num_tracks``,
    ``way_of_tracking``, ``duration_min_bucket`` (all int), plus ``height`` and the
    original ``stem`` string.
    """
    parts = stem.split("_")
    if len(parts) != len(STEM_TOKEN_NAMES):
        raise ValueError(
            f"Expected {len(STEM_TOKEN_NAMES)} tokens in stem {stem!r}, got {len(parts)}"
        )
    fields = {name: int(value) for name, value in zip(STEM_TOKEN_NAMES, parts)}
    fields["height"] = height_from_width(fields["width"])
    fields["stem"] = stem
    return fields


def stem_from_path(path):
    """Return the filename stem (no directory, no extension) for a path."""
    return os.path.splitext(os.path.basename(path))[0]


def is_holdout(video_id):
    """True if a video_id is in the IAA holdout range (three annotators)."""
    return config.HOLDOUT_VIDEO_ID_MIN <= int(video_id) <= config.HOLDOUT_VIDEO_ID_MAX


def load_manifest(path=None):
    """Load ``dataset_manifest.csv`` as a DataFrame indexed by ``stem``."""
    manifest_path = path or config.MANIFEST_PATH
    manifest = pd.read_csv(manifest_path)
    return manifest.set_index("stem", drop=False)


def stem_for_video_id(manifest, video_id):
    """Return the stem whose ``video_id`` matches, or None if absent."""
    match = manifest[manifest["video_id"].astype(int) == int(video_id)]
    if match.empty:
        return None
    return str(match.iloc[0]["stem"])
