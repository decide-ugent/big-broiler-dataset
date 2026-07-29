"""Step 10 — physically copy CUT TAS files into train/val/test by track id.

Filenames are ``{stem}_{track_id}_{segment}_{clip_idx}``; with a 7-token stem the
track id is token index 7. Routing uses the canonical bundled
``TAS_*_track_ids_v1.json``. The ``--debug`` / ``--video-stem`` flags restrict to
one clip stem (partial output; full dataset expected normally).
"""

import argparse
import json
import os
import shutil

from tqdm import tqdm

from _debug import add_debug_args, matches_stem, selected_stem

import config

HERE = os.path.dirname(os.path.abspath(__file__))

# Number of stem tokens before the appended track id in a CUT clip filename.
STEM_TOKEN_COUNT = 7


def split_dataset(folder_to_split, out_folder_name, dataset_root, dataset_output_root, stem=None):
    directory_to_split = os.path.join(dataset_root, folder_to_split)

    output_directory_train = os.path.join(dataset_output_root, "train", out_folder_name)
    output_directory_val = os.path.join(dataset_output_root, "val", out_folder_name)
    output_directory_test = os.path.join(dataset_output_root, "test", out_folder_name)
    os.makedirs(output_directory_train, exist_ok=True)
    os.makedirs(output_directory_val, exist_ok=True)
    os.makedirs(output_directory_test, exist_ok=True)

    with open(os.path.join(HERE, "TAS_train_track_ids_v1.json"), "r") as f:
        train_track_ids = json.load(f)
    with open(os.path.join(HERE, "TAS_val_track_ids_v1.json"), "r") as f:
        val_track_ids = json.load(f)
    with open(os.path.join(HERE, "TAS_test_track_ids_v1.json"), "r") as f:
        test_track_ids = json.load(f)

    print(f"Found {len(train_track_ids)} train track ids")
    print(f"Found {len(val_track_ids)} val track ids")
    print(f"Found {len(test_track_ids)} test track ids")

    all_files = os.listdir(directory_to_split)
    print(f"Total amount of files to split: {len(all_files)}")

    for filename in tqdm(all_files):
        if stem and not matches_stem(filename, stem):
            continue
        track_id = os.path.splitext(filename)[0].split("_")[STEM_TOKEN_COUNT]

        if track_id in train_track_ids:
            output_directory = output_directory_train
        elif track_id in val_track_ids:
            output_directory = output_directory_val
        elif track_id in test_track_ids:
            output_directory = output_directory_test
        else:
            print(f"Track {track_id} not found in any split")
            continue

        shutil.copy(os.path.join(directory_to_split, filename), os.path.join(output_directory, filename))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split TAS dataset into train/val/test splits")
    parser.add_argument("--folder_to_split", type=str, default="groundTruth",
                        help="Name of the folder to split (default: groundTruth)")
    parser.add_argument("--dataset-root", type=str, default=config.TAS_DATASET_DIR + "_CUT")
    parser.add_argument("--dataset-output-root", type=str, default=config.TAS_DATASET_DIR + "_CUT_SPLIT")
    add_debug_args(parser)
    args = parser.parse_args()

    split_dataset(
        args.folder_to_split, args.folder_to_split,
        args.dataset_root, args.dataset_output_root, stem=selected_stem(args),
    )
