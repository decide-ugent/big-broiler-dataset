"""Step 7 — greedy train/val/test split of track ids, balanced on rare activities.

Optional: the repo bundles the canonical ``TAS_*_track_ids_v1.json`` used for the
release. Re-running this step writes non-``_v1`` names so the canonical files are
never overwritten. The ``--debug`` / ``--video-stem`` flags are accepted for a
uniform CLI but have no effect here (this step operates on the aggregate counts).
"""

import argparse
import json
import os
import random

from _debug import add_debug_args  # noqa: F401  (uniform CLI; see module docstring)

import config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make balanced train/val/test track id splits.")
    parser.add_argument(
        "--activity-counts",
        type=str,
        default=os.path.join(config.PROCESSED_ROOT, "TAS_DATASET_320_20P_activity_counts.json"),
        help="Activity-counts JSON from step 6 (default: under PROCESSED_ROOT).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=os.path.join(config.PROCESSED_ROOT, "TAS"),
        help="Prefix for non-_v1 split JSONs (default: under PROCESSED_ROOT).",
    )
    add_debug_args(parser)
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.output_prefix))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.activity_counts, "r") as f:
        activity_counts = json.load(f)

    activities_to_balance = [
        "Out_Of_Sight", "Eat", "Drink", "Inactive", "Sleeping", "Short_Leg_Move",
        "Stretching", "Dust_Bathing", "Preening", "Feather_Pecking", "Panting",
        "Scratching", "Explor_Forag",
    ]

    all_activities = set()
    for acts in activity_counts.values():
        all_activities.update(acts.keys())
    all_activities = sorted(list(all_activities))
    all_activities = [a for a in all_activities if a and a != "NaN"]

    track_ids = list(activity_counts.keys())
    activity_matrix = {tid: {a: int(activity_counts[tid].get(a, 0)) for a in all_activities} for tid in track_ids}

    activity_totals = {}
    for activity in activities_to_balance:
        if activity in all_activities:
            total = sum(activity_matrix[tid][activity] for tid in track_ids)
            activity_totals[activity] = total

    sorted_activities = sorted(activity_totals.items(), key=lambda x: x[1])
    print("Activities sorted by total count (prioritizing rare ones):")
    for activity, count in sorted_activities:
        print(f"  {activity}: {count}")
    print()

    train_ids = []
    val_ids = []
    test_ids = []
    remaining_track_ids = track_ids[:]
    random.shuffle(remaining_track_ids)

    target_train = 0.76
    target_val = 0.12

    for activity, _ in sorted_activities:
        activity_track_ids = [tid for tid in remaining_track_ids if activity_matrix[tid][activity] > 0]
        if not activity_track_ids:
            continue
        n_activity = len(activity_track_ids)
        n_train_needed = int(n_activity * target_train)
        n_val_needed = int(n_activity * target_val)
        n_test_needed = n_activity - n_train_needed - n_val_needed

        train_ids.extend(activity_track_ids[:n_train_needed])
        val_ids.extend(activity_track_ids[n_train_needed:n_train_needed + n_val_needed])
        test_ids.extend(activity_track_ids[n_train_needed + n_val_needed:])

        remaining_track_ids = [tid for tid in remaining_track_ids if tid not in activity_track_ids]
        print(f"Balanced {activity}: {n_train_needed} train, {n_val_needed} val, {n_test_needed} test")

    n_remaining = len(remaining_track_ids)
    if n_remaining > 0:
        n_train_remaining = int(n_remaining * target_train)
        n_val_remaining = int(n_remaining * target_val)
        n_test_remaining = n_remaining - n_train_remaining - n_val_remaining

        train_ids.extend(remaining_track_ids[:n_train_remaining])
        val_ids.extend(remaining_track_ids[n_train_remaining:n_train_remaining + n_val_remaining])
        test_ids.extend(remaining_track_ids[n_train_remaining + n_val_remaining:])
        print(f"Distributed {n_remaining} remaining tracks: {n_train_remaining} train, {n_val_remaining} val, {n_test_remaining} test")

    random.shuffle(train_ids)
    random.shuffle(val_ids)
    random.shuffle(test_ids)

    with open(f"{args.output_prefix}_train_track_ids.json", "w") as f:
        json.dump(train_ids, f)
    with open(f"{args.output_prefix}_val_track_ids.json", "w") as f:
        json.dump(val_ids, f)
    with open(f"{args.output_prefix}_test_track_ids.json", "w") as f:
        json.dump(test_ids, f)
    print(f"Wrote {args.output_prefix}_{{train,val,test}}_track_ids.json (non-_v1; canonical *_v1.json kept).")
