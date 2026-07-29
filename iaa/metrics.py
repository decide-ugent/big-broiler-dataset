"""Temporal Action Segmentation metrics for inter-annotator agreement.

Frame accuracy, edit score, and segmental F1 (greedy IoU matching) used by the
``iaa`` heatmaps. Background / ignored classes default to
``["background", "Other"]``.
"""

import csv
from collections import Counter

DEFAULT_BG_CLASSES = ["background", "Other"]

# Synthetic axis labels for the segment-level confusion matrix (see
# ``accum_segment_tp_fp_fn_confusion``).
CONFUSION_SEG_NO_MATCH_COL = "(no segment match)"  # pred seg: no GT with positive raw IoU overlap
CONFUSION_FN_ROW_LABEL = "(no pred match)"  # GT seg never matched by any pred (FN by class)


def read_segments_csv(path):
    """Read a segments CSV (activity,startframe,endframe[,timestamp]) into a list of dicts
    with integer frame values. Extra columns are ignored."""
    try:
        with open(path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            segments = []
            for row in reader:
                try:
                    activity = row.get('activity', '').strip()
                    if not activity:
                        continue
                    start = int(float(row['startframe']))
                    end = int(float(row['endframe']))
                    segments.append({
                        'activity': activity,
                        'startframe': start,
                        'endframe': end,
                    })
                except (ValueError, TypeError, KeyError):
                    continue
            return segments
    except (FileNotFoundError, OSError):
        return []


def _filter_bg(segments, bg_class):
    """Remove segments whose activity is in bg_class."""
    return [s for s in segments if s['activity'] not in bg_class]


# ---------------------------------------------------------------------------
# Frame-wise accuracy  (matches eval_broiler: skip bg frames from count)
# ---------------------------------------------------------------------------

def _segments_to_frame_labels(segments, num_frames):
    """Expand segments into a per-frame label list."""
    labels = [''] * num_frames
    for seg in segments:
        start = max(0, seg['startframe'])
        end = min(num_frames, seg['endframe'])
        for i in range(start, end):
            labels[i] = seg['activity']
    return labels


def framewise_accuracy(segments_a, segments_b, num_frames, bg_class=None):
    """Frame-wise agreement percentage (0-100).

    Frames where *either* annotator's label is in bg_class are skipped,
    matching eval_broiler behaviour (which skips frames where GT is bg).
    Since this is IAA (no notion of GT), we skip if either is bg.
    """
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    if num_frames <= 0:
        return None
    fa = _segments_to_frame_labels(segments_a, num_frames)
    fb = _segments_to_frame_labels(segments_b, num_frames)
    correct = 0
    total = 0
    for a, b in zip(fa, fb):
        if a in bg_class or b in bg_class:
            continue
        total += 1
        if a == b:
            correct += 1
    if total == 0:
        return None
    return (correct / total) * 100


def framewise_accuracy_presence_for_class(
    segments_a, segments_b, num_frames, class_name, bg_class=None
):
    """Symmetric one-vs-rest agreement for *class_name* (0–100).

    On each frame where neither annotator is in *bg_class*, count whether both agree on
    whether the frame is labeled *class_name* (same boolean (label==class_name)).
    Skips frames where either side is background-like, matching :func:`framewise_accuracy`.
    """
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    if num_frames <= 0:
        return None
    fa = _segments_to_frame_labels(segments_a, num_frames)
    fb = _segments_to_frame_labels(segments_b, num_frames)
    correct = 0
    total = 0
    for a, b in zip(fa, fb):
        if a in bg_class or b in bg_class:
            continue
        total += 1
        if (a == class_name) == (b == class_name):
            correct += 1
    if total == 0:
        return None
    return (correct / total) * 100


def _non_bg_activity_names(segments_a, segments_b, bg_class=None):
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    names = set()
    for seg in segments_a + segments_b:
        act = (seg.get("activity") or "").strip()
        if act and act not in bg_class:
            names.add(act)
    return names


# ---------------------------------------------------------------------------
# Segmental edit score  (matches eval_broiler: filter bg before sequence)
# ---------------------------------------------------------------------------

def _ordered_label_sequence(segments, bg_class=None):
    """Extract ordered class sequence, merging consecutive duplicates.
    Segments with activity in bg_class are excluded first."""
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    filtered = _filter_bg(segments, bg_class)
    if not filtered:
        return []
    sorted_segs = sorted(filtered, key=lambda s: s['startframe'])
    seq = [sorted_segs[0]['activity']]
    for seg in sorted_segs[1:]:
        if seg['activity'] != seq[-1]:
            seq.append(seg['activity'])
    return seq


def _levenshtein(s1, s2):
    """Levenshtein edit distance between two sequences."""
    n, m = len(s1), len(s2)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[j] = min(prev[j] + 1, dp[j - 1] + 1, prev[j - 1] + cost)
    return dp[m]


def segmental_edit_score(segments_a, segments_b, bg_class=None):
    """Normalized edit score (0-100). Higher = more similar."""
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    seq_a = _ordered_label_sequence(segments_a, bg_class)
    seq_b = _ordered_label_sequence(segments_b, bg_class)
    if not seq_a and not seq_b:
        return 100.0
    if not seq_a or not seq_b:
        return 0.0
    dist = _levenshtein(seq_a, seq_b)
    return (1.0 - dist / max(len(seq_a), len(seq_b))) * 100


# ---------------------------------------------------------------------------
# Segmental F1 score  (matches eval_broiler f_score exactly)
#   - bg segments filtered out
#   - IoU = intersection / (max_end - min_start)   (span-based)
#   - matching: IoU * class_match vector, argmax
# ---------------------------------------------------------------------------

def segmental_f1(segments_a, segments_b, threshold, bg_class=None):
    """Segmental F1 at a given IoU overlap threshold (0-100).

    Uses the same matching strategy as eval_broiler.f_score:
      For each predicted segment, compute IoU against all GT segments,
      zero-out where class doesn't match, take argmax.
    """
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES

    pred = _filter_bg(segments_a, bg_class)
    gt = _filter_bg(segments_b, bg_class)

    if not pred and not gt:
        return 100.0
    if not pred or not gt:
        return 0.0

    p_labels = [s['activity'] for s in pred]
    p_starts = [s['startframe'] for s in pred]
    p_ends   = [s['endframe'] for s in pred]

    y_labels = [s['activity'] for s in gt]
    y_starts = [s['startframe'] for s in gt]
    y_ends   = [s['endframe'] for s in gt]

    tp = 0
    fp = 0
    hits = [False] * len(gt)

    for j in range(len(pred)):
        ious = []
        for k in range(len(gt)):
            intersection = min(p_ends[j], y_ends[k]) - max(p_starts[j], y_starts[k])
            union = max(p_ends[j], y_ends[k]) - min(p_starts[j], y_starts[k])
            if union <= 0:
                iou = 0.0
            else:
                iou = intersection / union
            class_match = 1.0 if p_labels[j] == y_labels[k] else 0.0
            ious.append(iou * class_match)

        if len(ious) == 0:
            fp += 1
            continue

        idx = max(range(len(ious)), key=lambda i: ious[i])

        if ious[idx] >= threshold and not hits[idx]:
            tp += 1
            hits[idx] = True
        else:
            fp += 1

    fn = len(gt) - sum(hits)

    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    if precision + recall == 0:
        return 0.0
    return 2.0 * (precision * recall) / (precision + recall) * 100


# ---------------------------------------------------------------------------
# Segment-level confusion counts (for per-activity confusion heatmaps)
# ---------------------------------------------------------------------------

def accum_segment_tp_fp_fn_confusion(segments_pred, segments_gt, threshold, bg_class=None):
    """TP/FP/FN-style counts for a (pred_class, gt_class) confusion (not scalar F1).

    Same greedy matching as :func:`segmental_f1`:
      - TP: IoU*class argmax, then IoU >= threshold on an unused GT segment.
      - FP: not a TP; its GT column is the class at the **raw IoU** argmax if any
        positive overlap exists, else ``CONFUSION_SEG_NO_MATCH_COL``.
      - FN: each unmatched GT segment -> row ``CONFUSION_FN_ROW_LABEL`` x GT class.

    Returns a Counter keyed by (pred_activity, gt_activity).
    """
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    ctr = Counter()
    NO = CONFUSION_SEG_NO_MATCH_COL
    FN = CONFUSION_FN_ROW_LABEL
    pred = _filter_bg(segments_pred, bg_class)
    gt = _filter_bg(segments_gt, bg_class)

    if not pred and not gt:
        return ctr
    if not pred:
        for s in gt:
            ctr[(FN, s['activity'])] += 1
        return ctr
    if not gt:
        for s in pred:
            ctr[(s['activity'], NO)] += 1
        return ctr

    p_labels = [s['activity'] for s in pred]
    p_starts = [s['startframe'] for s in pred]
    p_ends = [s['endframe'] for s in pred]
    y_labels = [s['activity'] for s in gt]
    y_starts = [s['startframe'] for s in gt]
    y_ends = [s['endframe'] for s in gt]
    hits = [False] * len(gt)

    for j in range(len(pred)):
        ious_cm = []
        raw_ious = []
        for k in range(len(gt)):
            intersection = min(p_ends[j], y_ends[k]) - max(p_starts[j], y_starts[k])
            union = max(p_ends[j], y_ends[k]) - min(p_starts[j], y_starts[k])
            iou = 0.0 if union <= 0 else intersection / union
            raw_ious.append(iou)
            class_match = 1.0 if p_labels[j] == y_labels[k] else 0.0
            ious_cm.append(iou * class_match)
        idx_cm = max(range(len(ious_cm)), key=lambda k: ious_cm[k])
        if ious_cm[idx_cm] >= threshold and not hits[idx_cm]:
            hits[idx_cm] = True
            ctr[(p_labels[j], y_labels[idx_cm])] += 1
        else:
            idx_raw = max(range(len(raw_ious)), key=lambda k: raw_ious[k])
            if raw_ious[idx_raw] > 0.0:
                ctr[(p_labels[j], y_labels[idx_raw])] += 1
            else:
                ctr[(p_labels[j], NO)] += 1

    for k in range(len(gt)):
        if not hits[k]:
            ctr[(FN, y_labels[k])] += 1
    return ctr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

METRIC_KEYS = ['edit_score', 'f1_10', 'f1_25', 'f1_50', 'accuracy']

METRIC_LABELS = {
    'edit_score': 'Edit Score',
    'f1_10': 'F1@10%',
    'f1_25': 'F1@25%',
    'f1_50': 'F1@50%',
    'accuracy': 'Accuracy',
}


def compute_all_metrics(segments_a, segments_b, num_frames, bg_class=None):
    """Compute all 5 TAS IAA metrics between two segment lists.

    bg_class: list of activity names to ignore (default: ["background", "Other"]).
    """
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    return {
        'edit_score': segmental_edit_score(segments_a, segments_b, bg_class),
        'f1_10': segmental_f1(segments_a, segments_b, 0.10, bg_class),
        'f1_25': segmental_f1(segments_a, segments_b, 0.25, bg_class),
        'f1_50': segmental_f1(segments_a, segments_b, 0.50, bg_class),
        'accuracy': framewise_accuracy(segments_a, segments_b, num_frames, bg_class),
    }


def compute_all_metrics_per_activity(segments_a, segments_b, num_frames, bg_class=None):
    """Per-activity IAA metrics for one video and one ordered annotator pair (a, b).

    Activities are the union of non-*bg_class* activity names appearing in either list.

    - *accuracy*: :func:`framewise_accuracy_presence_for_class` (symmetric one-vs-rest).
    - *edit_score*: segmental edit on intervals labeled *c* only (``bg_class=[]``).
    - *f1_*: segmental F1 on *c*-segments only, with *segments_a* as predictions and
      *segments_b* as reference (same directional convention as :func:`compute_all_metrics`).

    Returns:
        dict mapping activity name -> metric key -> float or None
    """
    if bg_class is None:
        bg_class = DEFAULT_BG_CLASSES
    activities = sorted(_non_bg_activity_names(segments_a, segments_b, bg_class))
    out = {}
    for c in activities:
        sega_c = [s for s in segments_a if s.get("activity") == c]
        segb_c = [s for s in segments_b if s.get("activity") == c]
        out[c] = {
            'edit_score': segmental_edit_score(sega_c, segb_c, []),
            'f1_10': segmental_f1(sega_c, segb_c, 0.10, []),
            'f1_25': segmental_f1(sega_c, segb_c, 0.25, []),
            'f1_50': segmental_f1(sega_c, segb_c, 0.50, []),
            'accuracy': framewise_accuracy_presence_for_class(
                segments_a, segments_b, num_frames, c, bg_class
            ),
        }
    return out
