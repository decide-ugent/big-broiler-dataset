"""Step 4 — cut each cropped track clip into per-activity segments.

Reads the ``activity`` column written by step 3, finds contiguous activity runs,
pads short runs where allowed, and exports one MP4 per segment grouped by activity.
"""

import argparse
import json
import os

import cv2
import pandas as pd
from tqdm import tqdm

from _debug import add_debug_args, restrict, selected_stem

import config


def cut_into_per_activity_segments(root_video_path, root_label_path, minimum_track_length_frames, output_path, max_padding_frames, stem=None, processed_root=None):
    os.makedirs(output_path, exist_ok=True)
    # Intermediate debug/audit dump — lives outside the repo with other processed artifacts.
    processed_root = processed_root or config.PROCESSED_ROOT
    os.makedirs(processed_root, exist_ok=True)
    expanded_clips_path = os.path.join(
        processed_root,
        f"expanded_clips_320_20P_{minimum_track_length_frames}F_{max_padding_frames}MP.json",
    )

    activities_to_exclude_from_padding = [
        "Inactive", "Sleeping", "Eat", "Drink", "Out_Of_Sight", "Sitting",
        "Standing", "Lying", "Explor_Forag", "Preening", "Panting", "Feather_Pecking",
    ]
    expanded_clips = []

    video_folders = restrict(sorted(os.listdir(root_video_path)), stem)
    for original_video_folder in video_folders:
        all_videos = os.listdir(os.path.join(root_video_path, original_video_folder))
        for video in tqdm(all_videos, desc="Processing videos"):
            label_path = os.path.join(root_label_path, original_video_folder, video.replace(".mp4", ".csv"))

            if not os.path.exists(label_path):
                print("ERROR, label path does not exist: ", label_path)
                break

            df = pd.read_csv(label_path)

            segments = []
            unique_activities = df["activity"].unique()

            maximum_video_frame = df["frame"].max()
            minimum_video_frame = df["frame"].min()

            for activity in unique_activities:
                activity_frames = df[df["activity"] == activity]["frame"].values
                if len(activity_frames) == 0:
                    continue

                ranges = []
                range_start = activity_frames[0]
                prev_frame = activity_frames[0]

                for frame in activity_frames[1:]:
                    if frame != prev_frame + 1:
                        ranges.append((range_start, prev_frame))
                        range_start = frame
                    prev_frame = frame

                ranges.append((range_start, prev_frame))

                for start, end in ranges:
                    segment_length = end - start + 1
                    if segment_length < minimum_track_length_frames:
                        if activity in activities_to_exclude_from_padding:
                            print(f"Skipping {activity} because it is in the excluded list")
                            continue
                        total_padding_needed = minimum_track_length_frames - segment_length

                        if total_padding_needed >= max_padding_frames:
                            print(f"Skipping {activity} because it requires too much padding")
                            continue

                        padding_before = total_padding_needed // 2
                        padding_after = total_padding_needed - padding_before

                        new_start = max(minimum_video_frame, start - padding_before)
                        new_end = min(maximum_video_frame, end + padding_after)

                        start_padding_used = start - new_start
                        end_padding_used = new_end - end

                        if start_padding_used < padding_before:
                            remaining_padding = padding_before - start_padding_used
                            new_end = min(maximum_video_frame, new_end + remaining_padding)
                        elif end_padding_used < padding_after:
                            remaining_padding = padding_after - end_padding_used
                            new_start = max(minimum_video_frame, new_start - remaining_padding)
                        print(f"Segment {activity} from {start} to {end} padded to {new_start} to {new_end}")
                        expanded_clips.append({
                            "activity": activity,
                            "start_frame": str(new_start),
                            "end_frame": str(new_end),
                            "original_start_frame": str(start),
                            "original_end_frame": str(end),
                            "original_video_folder": original_video_folder,
                            "video": video,
                        })
                    else:
                        new_start = start
                        new_end = end

                    segments.append({
                        "activity": activity,
                        "start_frame": new_start,
                        "end_frame": new_end,
                    })

            segments = sorted(segments, key=lambda x: x["start_frame"])

            for activity in unique_activities:
                if type(activity) == str:
                    activity_dir = os.path.join(output_path, activity)
                    os.makedirs(activity_dir, exist_ok=True)

            video_path = os.path.join(root_video_path, original_video_folder, video)
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            for i, segment in enumerate(segments):
                activity = segment["activity"]
                if type(activity) != str:
                    continue
                start_frame = segment["start_frame"]
                end_frame = segment["end_frame"]
                duration = (end_frame - start_frame + 1) / fps

                output_path_video = os.path.join(output_path, activity, original_video_folder + "_" + video[:-4] + f"_{i:04d}.mp4")

                start_time = start_frame / fps

                ffmpeg_cmd = f"ffmpeg -y -ss {start_time} -i {video_path} -t {duration} -c copy {output_path_video} -loglevel error"
                os.system(ffmpeg_cmd)

        with open(expanded_clips_path, "w") as f:
            json.dump(expanded_clips, f, default=str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cut videos into per-activity segments.")
    parser.add_argument("--minimum_track_length_frames", type=int, required=True, help="Minimum track length in frames (required)")
    parser.add_argument("--max_padding_frames", type=int, default=16, help="Maximum padding frames (default: 16)")
    parser.add_argument("--tas-dataset", type=str, default=config.TAS_DATASET_DIR)
    parser.add_argument("--processed-root", type=str, default=config.PROCESSED_ROOT)
    parser.add_argument("--output_path", type=str, default=None, help="Output TAD dataset root (default derived from PROCESSED_ROOT).")
    add_debug_args(parser)
    args = parser.parse_args()

    root_video_path = os.path.join(args.tas_dataset, "videos")
    root_label_path = os.path.join(args.tas_dataset, "labels")

    output_path = args.output_path or os.path.join(
        args.processed_root, f"TAD_DATASET_320_20P_{args.minimum_track_length_frames}F"
    )
    cut_into_per_activity_segments(
        root_video_path, root_label_path, args.minimum_track_length_frames,
        output_path, args.max_padding_frames, stem=selected_stem(args),
        processed_root=args.processed_root,
    )
