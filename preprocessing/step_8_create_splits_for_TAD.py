"""Step 8 — build train/val/test sample lists (CSV) for the TAD action/posture sets.

Each clip filename is ``{stem}_{track_id}_{tas_segment}_{activity_segment}[_{clip_segment}]``;
with a 7-token stem the track id is token index 7. Tracks are routed to train/val
using the canonical bundled ``TAS_*_track_ids_v1.json``. Per-class TRAIN_MIN/MAX
and VAL_MAX caps balance the lists. The ``--debug`` / ``--video-stem`` flags
restrict processing to one clip stem (partial output; full dataset expected normally).
"""

import argparse
import json
import os
import random
import shutil

from tqdm import tqdm

from _debug import add_debug_args, matches_stem, selected_stem

import config

HERE = os.path.dirname(os.path.abspath(__file__))

# Number of stem tokens before the appended track id in a TAD clip filename.
STEM_TOKEN_COUNT = 7


def create_splits_for_TAD(dataset_type, TAD_ROOT, TAD_FILES_FOR_TRAINING_ROOT, TRAIN_MAX, TRAIN_MIN, VAL_MAX, stem=None):
    if dataset_type == "actions":
        activities_to_add = [
            "Out_Of_Sight", "Eat", "Drink", "Inactive", "Sleeping", "Short_Leg_Move",
            "Stretching", "Dust_Bathing", "Preening", "Feather_Pecking", "Panting",
            "Scratching", "Explor_Forag",
        ]
    elif dataset_type == "postures":
        activities_to_add = ["Locomotion", "Sitting", "Lying", "Standing"]
    else:
        raise ValueError(f"Invalid dataset type: {dataset_type}")

    activities_to_id = {activity: idx for idx, activity in enumerate(activities_to_add)}

    with open(os.path.join(HERE, "TAS_train_track_ids_v1.json"), "r") as f:
        train_track_ids = json.load(f)
    with open(os.path.join(HERE, "TAS_val_track_ids_v1.json"), "r") as f:
        val_track_ids = json.load(f)

    with open(os.path.join(TAD_FILES_FOR_TRAINING_ROOT, "activities_to_id.json"), "w") as f:
        json.dump(activities_to_id, f)
    with open(os.path.join(TAD_FILES_FOR_TRAINING_ROOT, "all_activities.txt"), "w") as f:
        for activity in activities_to_add:
            f.write(f"{activity}\n")

    train_counts = {activity: 0 for activity in activities_to_add}
    val_counts = {activity: 0 for activity in activities_to_add}

    random.seed(42)

    train_samples = {activity: [] for activity in activities_to_add}
    val_samples = {activity: [] for activity in activities_to_add}

    for action in tqdm(activities_to_add):
        action_path = os.path.join(TAD_ROOT, action)
        if not os.path.isdir(action_path):
            # Expected when an activity never occurs (e.g. single-clip debug runs).
            print(f"Skipping missing activity folder: {action_path}")
            continue
        for video in os.listdir(action_path):
            if stem and not matches_stem(video, stem):
                continue
            video_path = os.path.join(action_path, video)
            video_clip_name_split = os.path.splitext(video)[0].split("_")

            track_id = video_clip_name_split[STEM_TOKEN_COUNT]

            if track_id in train_track_ids:
                train_samples[action].append(f"{video_path} {activities_to_id[action]}")
                train_counts[action] += 1
            elif track_id in val_track_ids:
                val_samples[action].append(f"{video_path} {activities_to_id[action]}")
                val_counts[action] += 1

    train_csv_path = os.path.join(TAD_FILES_FOR_TRAINING_ROOT, "train.csv")
    val_csv_path = os.path.join(TAD_FILES_FOR_TRAINING_ROOT, "val.csv")
    test_csv_path = os.path.join(TAD_FILES_FOR_TRAINING_ROOT, "test.csv")

    open(train_csv_path, "w").close()
    open(val_csv_path, "w").close()
    open(test_csv_path, "w").close()

    train_added = {activity: 0 for activity in activities_to_add}
    train_removed = {activity: 0 for activity in activities_to_add}
    val_removed = {activity: 0 for activity in activities_to_add}

    for activity in activities_to_add:
        samples = train_samples[activity]
        n = len(samples)
        if n > TRAIN_MAX:
            samples = random.sample(samples, TRAIN_MAX)
            train_removed[activity] = n - TRAIN_MAX
        elif n < TRAIN_MIN and n > 0:
            multiplier = TRAIN_MIN // n
            remainder = TRAIN_MIN % n
            samples = samples * multiplier + random.sample(samples, remainder)
            train_added[activity] = TRAIN_MIN - n
        if samples:
            with open(train_csv_path, "a") as tf:
                for s in samples:
                    tf.write(s + "\n")

        val_samps = val_samples[activity]
        n_val = len(val_samps)
        if n_val > VAL_MAX:
            val_samps = random.sample(val_samps, VAL_MAX)
            val_removed[activity] = n_val - VAL_MAX
        if val_samps:
            with open(val_csv_path, "a") as vf:
                for s in val_samps:
                    vf.write(s + "\n")
            with open(test_csv_path, "a") as tf:
                for s in val_samps:
                    tf.write(s + "\n")

    for activity in activities_to_add:
        train_counts[activity] = min(max(len(train_samples[activity]), TRAIN_MIN), TRAIN_MAX) if len(train_samples[activity]) > 0 else 0
        val_counts[activity] = min(len(val_samples[activity]), VAL_MAX) if len(val_samples[activity]) > 0 else 0

    print("\nSummary of samples per activity:")
    print(f"{'Activity':<20} {'Train':>10} {'Validation':>12} {'Train+':>10} {'Train-':>10} {'Val-':>10}")
    print("-" * 76)
    for activity in activities_to_add:
        print(f"{activity:<20} {train_counts[activity]:>10} {val_counts[activity]:>12} {train_added[activity]:>10} {train_removed[activity]:>10} {val_removed[activity]:>10}")

    summary_file_path = os.path.join(TAD_FILES_FOR_TRAINING_ROOT, "summary_samples_per_activity.txt")
    with open(summary_file_path, "w") as summary_file:
        summary_file.write("Summary of samples per activity (with added/removed samples):\n")
        summary_file.write(f"{'Activity':<20} {'Train':>10} {'Validation':>12} {'Train+':>10} {'Train-':>10} {'Val-':>10}\n")
        summary_file.write("-" * 76 + "\n")
        for activity in activities_to_add:
            summary_file.write(f"{activity:<20} {train_counts[activity]:>10} {val_counts[activity]:>12} {train_added[activity]:>10} {train_removed[activity]:>10} {val_removed[activity]:>10}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create train/val/test sample lists for TAD.")
    parser.add_argument("--processed-root", type=str, default=config.PROCESSED_ROOT)
    add_debug_args(parser)
    args = parser.parse_args()

    stem = selected_stem(args)

    dataset_types = ["actions", "postures"]
    temporal_contexts = ["32F_1_6S", "64F_3S", "128F_6S"]

    caps_ = {
        "actions": {
            "32F_1_6S": (5000, 500, 1000),
            "64F_3S": (3500, 350, 600),
            "128F_6S": (2000, 200, 400),
        },
        "postures": {
            "32F_1_6S": (5000, 500, 500),
            "64F_3S": (3500, 350, 300),
            "128F_6S": (2000, 200, 150),
        },
    }

    for dataset_type in dataset_types:
        for temporal_context in temporal_contexts:
            TAD_ROOT = os.path.join(args.processed_root, f"TAD_DATASET_320_20P_{temporal_context}")
            TAD_FILES_FOR_TRAINING_ROOT = os.path.join(args.processed_root, f"TRAINING_FILES_{temporal_context}_{dataset_type}")

            if not os.path.isdir(TAD_ROOT):
                print(f"Skipping {TAD_ROOT} (does not exist)")
                continue

            if os.path.exists(TAD_FILES_FOR_TRAINING_ROOT):
                print(f"Removing {TAD_FILES_FOR_TRAINING_ROOT}")
                shutil.rmtree(TAD_FILES_FOR_TRAINING_ROOT)

            os.makedirs(TAD_FILES_FOR_TRAINING_ROOT, exist_ok=True)
            create_splits_for_TAD(dataset_type, TAD_ROOT, TAD_FILES_FOR_TRAINING_ROOT, *caps_[dataset_type][temporal_context], stem=stem)
