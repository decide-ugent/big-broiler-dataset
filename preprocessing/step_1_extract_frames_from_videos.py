"""Step 1 — extract frames from each source video at 25 fps.

Reads the release ``annotations/`` + ``videos/`` folders and writes one frame
folder per clip under ``config.FRAMES_DIR``.
"""

import argparse
import glob
import os
import subprocess

from _debug import add_debug_args, restrict, selected_stem

import config
import filename_utils


def extract_frames(video_path, output_dir):
    """Extract frames as ``000000.jpg``, ``000001.jpg``, … (0-indexed).

    Annotation CSVs use 0-based frame indices. FFmpeg's image2 muxer defaults to
    starting at 1 (``000001.jpg``), which shifts every frame by one relative to
    the labels — so we force ``-start_number 0``.
    """
    os.makedirs(output_dir, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", "fps=25",
        "-q:v", "0",
        "-start_number", "0",
        os.path.join(output_dir, "%06d.jpg"),
    ]
    try:
        subprocess.run(ffmpeg_cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error extracting frames from {video_path}: {e}")
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from videos at 25 fps.")
    parser.add_argument("--annotations", type=str, default=config.ANNOTATIONS_DIR)
    parser.add_argument("--videos", type=str, default=config.VIDEOS_DIR)
    parser.add_argument("--frames", type=str, default=config.FRAMES_DIR)
    add_debug_args(parser)
    args = parser.parse_args()

    os.makedirs(args.frames, exist_ok=True)

    all_annotation_files = sorted(glob.glob(os.path.join(args.annotations, "*.csv")))
    all_annotation_files = restrict(all_annotation_files, selected_stem(args))

    for annotation_file in all_annotation_files:
        stem = filename_utils.stem_from_path(annotation_file)
        print(stem)

        frames_path = os.path.join(args.frames, stem)
        if os.path.exists(frames_path):
            print(f"{frames_path} already exists")
            continue
        os.makedirs(frames_path, exist_ok=True)

        video_path = os.path.join(args.videos, stem + ".mp4")
        print(video_path)
        print(frames_path)
        extract_frames(video_path, frames_path)
