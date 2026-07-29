"""Shared ``--debug`` / ``--video-stem`` helpers for the preprocessing steps.

When a single stem is selected, each step restricts its input list (annotation
CSVs, per-video folders, or generated clips) to entries belonging to that stem
before processing. With no flag, the full dataset is processed.
"""

import os
import sys

# Allow ``python preprocessing/step_X.py`` to import top-level config.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402


def add_debug_args(parser):
    """Add ``--debug`` and ``--video-stem`` to an argparse parser."""
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Process only the default debug clip ({config.DEBUG_VIDEO_STEM}).",
    )
    parser.add_argument(
        "--video-stem",
        type=str,
        default=None,
        help="Process only this stem (overrides --debug).",
    )
    return parser


def selected_stem(args):
    """Return the single stem to restrict to, or None for a full-dataset run."""
    if getattr(args, "video_stem", None):
        return args.video_stem
    if getattr(args, "debug", False):
        return config.DEBUG_VIDEO_STEM
    return None


def matches_stem(name, stem):
    """True if ``name`` (a path, folder, or clip filename) belongs to ``stem``."""
    base = os.path.basename(str(name))
    name_stem = os.path.splitext(base)[0]
    return name_stem == stem or base.startswith(stem + "_") or base.startswith(stem + ".")


def restrict(names, stem):
    """Filter an iterable of names/paths to those belonging to ``stem`` (no-op if None)."""
    if not stem:
        return list(names)
    return [n for n in names if matches_stem(n, stem)]
