"""Interactive OpenCV viewer for the broiler dataset.

One persistent window scales the view to 1080p/4K for readability while playback
targets the dataset annotation rate (25 fps). Actual shown FPS can be lower on
dense clips (many tracks/labels) or heavier decode — the panel reports both.
Video is upscaled first; overlays and legend are drawn at the target resolution.
Holdout clips (092-101) come first, then the rest by annotation density.

Examples::

    python visualize_dataset.py
    python visualize_dataset.py --resolution 1080p
    python visualize_dataset.py --resolution 4k
"""

from __future__ import annotations

import argparse
import builtins
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from colorhash import ColorHash

import config
import filename_utils


def _ensure_opencv_qt_fonts() -> None:
    """Avoid OpenCV Qt warnings about missing cv2/qt/fonts (symlink system DejaVu)."""
    qt_fonts = os.path.join(os.path.dirname(cv2.__file__), "qt", "fonts")
    try:
        if os.path.isdir(qt_fonts) and any(
            n.lower().endswith((".ttf", ".otf")) for n in os.listdir(qt_fonts)
        ):
            return
        candidates = (
            "/usr/share/fonts/truetype/dejavu",
            "/usr/share/fonts/TTF",
            "/usr/share/fonts/truetype/liberation",
        )
        src = next((d for d in candidates if os.path.isdir(d)), None)
        if src is None:
            return
        os.makedirs(qt_fonts, exist_ok=True)
        for name in os.listdir(src):
            if not name.lower().endswith((".ttf", ".otf")):
                continue
            dst = os.path.join(qt_fonts, name)
            if os.path.lexists(dst):
                continue
            try:
                os.symlink(os.path.join(src, name), dst)
            except OSError:
                break
    except OSError:
        pass


_ensure_opencv_qt_fonts()

WINDOW_NAME = "Big Broiler Dataset Viewer"

# Panel layout at reference width 1920 px; scales with --resolution / --display-width.
REF_DISPLAY_WIDTH = 1920
REF_PANEL_HEIGHT = 76

DISPLAY_PRESETS = {
    "1080p": 1920,
    "4k": 3840,
}

PANEL_BG = (26, 26, 30)
PANEL_TEXT = (230, 230, 235)
PANEL_MUTED = (140, 140, 150)
CHIP_ON = (48, 120, 72)
CHIP_OFF = (55, 55, 62)
CHIP_BORDER = (90, 90, 98)
CHIP_TEXT = (245, 245, 250)
NAV_BTN = (64, 64, 72)
NAV_BTN_HOVER = (82, 82, 92)
NAV_ACTIVE = (70, 110, 160)


@dataclass
class ViewerState:
    show_bboxes: bool = True
    show_labels: bool = True
    show_track_ids: bool = False
    label_mode: str = "ground"
    playback_speed: float = 1.0
    paused: bool = False


@dataclass
class HitRegion:
    key: str
    rect: Tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class ClipRecord:
    stem: str
    video_path: str
    label_path: str
    info: dict
    density: float
    unique_frames: int
    is_holdout: bool


@dataclass
class ViewerSession:
    """Mutable session state shared across clip switches in one window."""
    playlist: List[ClipRecord]
    clip_index: int
    display_width: int
    state: ViewerState
    hit_regions: List[HitRegion] = field(default_factory=list)
    display_video_height: int = 0
    panel_top_y: int = 0
    shown_fps: float = 0.0
    native_size: str = ""
    chips: list = field(default_factory=list)


def _ui_scale(display_width: int) -> float:
    return display_width / REF_DISPLAY_WIDTH


def _panel_height(display_width: int) -> int:
    return max(int(REF_PANEL_HEIGHT * _ui_scale(display_width)), 72)


def _text_thickness(scale: float, *, base: float = 1.6) -> int:
    return max(2, int(round(base * scale)))


def _font_size(ref: float, scale: float) -> float:
    return ref * scale


def _put_text_right(panel, text, right_x, y, font_scale, color, thickness=1) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.putText(
        panel, text, (right_x - tw, y),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA,
    )


# Working resolution for decode normalization (matches 1080p sources).
WORKING_WIDTH = 1920
WORKING_HEIGHT = 1080


def _normalize_to_1080p(native_frame: np.ndarray) -> np.ndarray:
    """Downscale wider-than-1080p sources (e.g. 2688×1520) to 1920×1080.

    2688 clips are slightly taller than 16:9; we scale to cover 1920×1080 and
    center-crop so the later 4K path matches true 1080p videos (and we never
    trigger an expensive full-frame downscale in the fixed canvas).
    """
    native_h, native_w = native_frame.shape[:2]
    if native_w == WORKING_WIDTH and native_h == WORKING_HEIGHT:
        return native_frame
    if native_w < WORKING_WIDTH and native_h < WORKING_HEIGHT:
        return native_frame

    scale = max(WORKING_WIDTH / native_w, WORKING_HEIGHT / native_h)
    new_w = max(WORKING_WIDTH, int(round(native_w * scale)))
    new_h = max(WORKING_HEIGHT, int(round(native_h * scale)))
    resized = cv2.resize(native_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = max(0, (new_w - WORKING_WIDTH) // 2)
    y0 = max(0, (new_h - WORKING_HEIGHT) // 2)
    return resized[y0 : y0 + WORKING_HEIGHT, x0 : x0 + WORKING_WIDTH].copy()


def _upscale_frame(frame: np.ndarray, display_width: int) -> Tuple[np.ndarray, int]:
    """Scale to the fixed 16:9 display video area (never taller than the canvas)."""
    video_h = int(round(display_width * 9 / 16))
    h, w = frame.shape[:2]
    if w == display_width and h == video_h:
        return frame, video_h

    scale = min(display_width / w, video_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    if new_w == display_width and new_h == video_h:
        return resized, video_h

    canvas = np.zeros((video_h, display_width, 3), dtype=frame.dtype)
    y0 = (video_h - new_h) // 2
    x0 = (display_width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas, video_h


def _fit_to_canvas(composite: np.ndarray, canvas_w: int, canvas_h: int) -> Tuple[np.ndarray, float]:
    """Pad composite to the fixed canvas (top-aligned). Avoids per-frame downscale."""
    ch, cw = composite.shape[:2]
    if ch == canvas_h and cw == canvas_w:
        return composite, 1.0
    if cw > canvas_w or ch > canvas_h:
        # Should be rare after 16:9-safe upscale; keep as safety net.
        scale = min(canvas_w / cw, canvas_h / ch)
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        composite = cv2.resize(composite, (new_w, new_h), interpolation=cv2.INTER_AREA)
        ch, cw = composite.shape[:2]
        canvas = np.full((canvas_h, canvas_w, 3), PANEL_BG, dtype=np.uint8)
        canvas[:ch, :cw] = composite
        return canvas, scale
    canvas = np.full((canvas_h, canvas_w, 3), PANEL_BG, dtype=np.uint8)
    canvas[:ch, :cw] = composite
    return canvas, 1.0


def _draw_badge(
    frame: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    bg_color: Tuple[int, int, int],
    *,
    font: float,
    font_thick: int,
    line_scale: float,
    align: str = "left",
) -> None:
    """Draw text with a coloured background badge."""
    (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, font_thick)
    pad = int(4 * line_scale)
    if align == "right":
        rect_x1 = anchor_x - text_width - pad * 2
        rect_x2 = anchor_x + pad
        text_x = anchor_x - text_width - pad
    else:
        rect_x1 = anchor_x - pad
        rect_x2 = anchor_x + text_width + pad * 2
        text_x = anchor_x
    cv2.rectangle(
        frame,
        (rect_x1, builtins.int(anchor_y - text_height - pad)),
        (rect_x2, builtins.int(anchor_y + pad)),
        bg_color, -1,
    )
    cv2.putText(
        frame, text, (text_x, anchor_y),
        cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), font_thick, cv2.LINE_AA,
    )


def _clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value).strip()
    return "" if not s or s.lower() == "nan" else s


def _sorted_comma_phrase(s):
    parts = [t.strip() for t in s.replace(";", ",").split(",") if t.strip()]
    return ", ".join(sorted(set(parts))) if parts else ""


def _label_columns(label_mode):
    if label_mode == "ground":
        return "actions_ground", "postures_ground"
    return f"actions_annotator_{label_mode}", f"postures_annotator_{label_mode}"


def _display_lines_for_track(track_group, columns, label_mode):
    action_col, posture_col = _label_columns(label_mode)
    cols = set(columns)
    if action_col not in cols and posture_col not in cols:
        return []
    row = track_group.iloc[0]
    lines = []
    if action_col in cols:
        ap = _sorted_comma_phrase(_clean(row[action_col]))
        if ap:
            lines.append(f"A:{ap}")
    if posture_col in cols:
        pp = _sorted_comma_phrase(_clean(row[posture_col]))
        if pp:
            lines.append(f"P:{pp}")
    return lines


def _clip_frame_id(fid, last_idx):
    return fid if fid <= last_idx else last_idx


def _density_from_manifest_row(row) -> Tuple[float, int]:
    unique_frames = int(row.get("unique_frames") or 0)
    total_rows = int(row.get("total_csv_rows") or 0)
    if unique_frames > 0 and total_rows > 0:
        return total_rows / unique_frames, unique_frames
    tpf = row.get("tracks_per_annotated_frame")
    if pd.notna(tpf) and unique_frames > 0:
        return float(tpf), unique_frames
    return 0.0, unique_frames


def _density_from_csv(label_path: str) -> Tuple[float, int]:
    df = pd.read_csv(label_path, usecols=["frame"])
    unique_frames = int(df["frame"].nunique())
    total_rows = int(len(df))
    return (total_rows / unique_frames) if unique_frames else 0.0, unique_frames


def build_playlist(
    manifest: pd.DataFrame,
    annotations_dir: str,
    videos_dir: str,
    *,
    only_stem: Optional[str] = None,
) -> List[ClipRecord]:
    """Holdout clips first, then by density (high→low), then length (long→short)."""
    candidates: List[ClipRecord] = []
    stems = [only_stem] if only_stem else [str(s) for s in manifest["stem"].tolist()]

    for s in stems:
        label_path = os.path.join(annotations_dir, f"{s}.csv")
        video_path = os.path.join(videos_dir, f"{s}.mp4")
        if not os.path.isfile(label_path) or not os.path.isfile(video_path):
            continue
        info = filename_utils.parse_stem(s)
        if s in manifest.index:
            density, unique_frames = _density_from_manifest_row(manifest.loc[s])
        else:
            density, unique_frames = _density_from_csv(label_path)
        candidates.append(
            ClipRecord(
                stem=s,
                video_path=video_path,
                label_path=label_path,
                info=info,
                density=density,
                unique_frames=unique_frames,
                is_holdout=filename_utils.is_holdout(info["video_id"]),
            )
        )

    if not only_stem:
        candidates.sort(
            key=lambda c: (
                not c.is_holdout,
                -c.density,
                -c.unique_frames,
                c.stem,
            )
        )
    return candidates


def playlist_start_index(playlist: List[ClipRecord], video_id: Optional[int]) -> int:
    if video_id is None:
        return 0
    for i, clip in enumerate(playlist):
        if clip.info["video_id"] == int(video_id):
            return i
    raise SystemExit(f"No clip with video_id {video_id} in the playlist.")


def _short_stem(stem: str, max_len: int = 28) -> str:
    if len(stem) <= max_len:
        return stem
    return stem[: max_len - 3] + "..."


def _draw_action_button(
    panel,
    x: int,
    y: int,
    h: int,
    label: str,
    *,
    scale: float,
    active: bool = False,
    muted: bool = False,
    fixed_width: Optional[int] = None,
) -> Tuple[HitRegion, int]:
    font = _font_size(0.44, scale)
    thick = _text_thickness(scale)
    pad_x = int(14 * scale)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
    w = fixed_width if fixed_width is not None else tw + 2 * pad_x
    if active:
        fill = NAV_ACTIVE
        text_color = CHIP_TEXT
    elif muted:
        fill = CHIP_OFF
        text_color = PANEL_MUTED
    else:
        fill = NAV_BTN
        text_color = CHIP_TEXT
    cv2.rectangle(panel, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(panel, (x, y), (x + w, y + h), CHIP_BORDER, max(1, int(round(scale))))
    tx = x + max(pad_x, (w - tw) // 2)
    ty = y + (h + th) // 2
    cv2.putText(panel, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font, text_color, thick, cv2.LINE_AA)
    return HitRegion(label, (x, y, x + w, y + h)), w


def render_bottom_panel(
    session: ViewerSession,
    clip: ClipRecord,
    *,
    frame_index: int,
    total_frames: int,
    target_fps: float,
) -> np.ndarray:
    w = session.display_width
    h = _panel_height(w)
    scale = _ui_scale(w)
    margin = int(8 * scale)
    panel = np.full((h, w, 3), PANEL_BG, dtype=np.uint8)
    session.hit_regions = []

    idx = session.clip_index
    total = len(session.playlist)
    st = session.state

    font_body = _font_size(0.42, scale)
    font_title = _font_size(0.46, scale)
    font_chip = _font_size(0.40, scale)
    thick_body = _text_thickness(scale, base=1.4)
    thick_title = _text_thickness(scale, base=1.8)
    thick_chip = _text_thickness(scale, base=1.6)

    row1_y = int(5 * scale)
    btn_h = int(28 * scale)
    btn_gap = int(6 * scale)
    x = margin

    # --- Row 1: transport + clip title + playback status ---
    if idx > 0:
        region, bw = _draw_action_button(panel, x, row1_y, btn_h, "<< Prev  P", scale=scale)
        session.hit_regions.append(HitRegion("prev", region.rect))
        x += bw + btn_gap
    else:
        cv2.putText(
            panel, "(first)", (x, row1_y + int(20 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, font_body, PANEL_MUTED, thick_body, cv2.LINE_AA,
        )
        x += int(72 * scale) + btn_gap

    play_labels = ("Pause  Space", "Play  Space")
    play_label = play_labels[0] if not st.paused else play_labels[1]
    (tw_pause, _), _ = cv2.getTextSize(play_labels[0], cv2.FONT_HERSHEY_SIMPLEX, _font_size(0.44, scale), _text_thickness(scale))
    (tw_play, _), _ = cv2.getTextSize(play_labels[1], cv2.FONT_HERSHEY_SIMPLEX, _font_size(0.44, scale), _text_thickness(scale))
    play_btn_w = max(tw_pause, tw_play) + 2 * int(14 * scale)
    region, bw = _draw_action_button(
        panel, x, row1_y, btn_h, play_label, scale=scale, active=st.paused, fixed_width=play_btn_w,
    )
    session.hit_regions.append(HitRegion("play_pause", region.rect))
    x += bw + btn_gap

    if idx + 1 < total:
        region, bw = _draw_action_button(panel, x, row1_y, btn_h, "Next  N >>", scale=scale)
        session.hit_regions.append(HitRegion("next", region.rect))
        x += bw + int(14 * scale)
    else:
        cv2.putText(
            panel, "(last)", (x, row1_y + int(20 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, font_body, PANEL_MUTED, thick_body, cv2.LINE_AA,
        )
        x += int(72 * scale) + int(14 * scale)

    tag = "  [IAA]" if clip.is_holdout else ""
    title = f"Clip {idx + 1}/{total}  vid {clip.info['video_id']:03d}  {clip.stem}{tag}"
    title_max_w = w - x - int(280 * scale)
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_title, thick_title)
    if tw > title_max_w and title_max_w > int(120 * scale):
        font_title = font_title * (title_max_w / tw)
        thick_title = max(2, int(round(thick_title * (title_max_w / tw))))
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_title, thick_title)
    title_x = x + max(0, (title_max_w - tw) // 2)
    cv2.putText(
        panel, title, (title_x, row1_y + int(20 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX, font_title, PANEL_TEXT, thick_title, cv2.LINE_AA,
    )

    status_top = (
        f"frame {frame_index}/{max(total_frames - 1, 0)}  "
        f"{st.playback_speed:.2g}x  target {target_fps:.0f} fps"
    )
    if session.shown_fps > 0:
        status_bot = f"shown {session.shown_fps:.1f} fps"
    else:
        status_bot = "shown — fps"
    _put_text_right(panel, status_top, w - margin, row1_y + int(14 * scale), font_body, PANEL_MUTED, thick_body)
    _put_text_right(panel, status_bot, w - margin, row1_y + int(28 * scale), font_body, PANEL_TEXT, thick_body)

    # --- Row 2: metadata + toggle chips ---
    row2_y = row1_y + btn_h + int(6 * scale)
    native = session.native_size or "?"
    left_meta = (
        f"{native}  setup {clip.info['setup_id']}  age {clip.info['age']}d  "
        f"density {clip.density:.2f}  {clip.unique_frames} ann frames"
    )
    (lmw, _), _ = cv2.getTextSize(left_meta, cv2.FONT_HERSHEY_SIMPLEX, font_body, thick_body)
    cv2.putText(
        panel, left_meta, (margin, row2_y + int(18 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX, font_body, PANEL_MUTED, thick_body, cv2.LINE_AA,
    )

    chip_y = row2_y
    chip_h = btn_h
    pad_x = int(12 * scale)
    chip_gap = int(6 * scale)
    chip_defs = [
        ("bboxes", f"Bboxes {'ON' if st.show_bboxes else 'OFF'}", st.show_bboxes),
        ("labels", f"Labels {'ON' if st.show_labels else 'OFF'}", st.show_labels),
        ("track_ids", f"Track IDs {'ON' if st.show_track_ids else 'OFF'}", st.show_track_ids),
    ]
    if clip.is_holdout:
        for mode, lab in [("ground", "Ground"), ("1", "Ann 1"), ("2", "Ann 2"), ("3", "Ann 3")]:
            on = st.label_mode == mode
            chip_defs.append((f"ann_{mode}" if mode != "ground" else "ann_ground", lab, on))

    chip_sizes = []
    for _key, label, _on in chip_defs:
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_chip, thick_chip)
        chip_sizes.append(tw + 2 * pad_x)
    total_chip_w = sum(chip_sizes) + chip_gap * max(len(chip_defs) - 1, 0)
    chip_band_start = margin + lmw + int(16 * scale)
    chip_band_end = w - margin
    chip_band_w = max(int(120 * scale), chip_band_end - chip_band_start)
    chip_x = chip_band_start + max(0, (chip_band_w - total_chip_w) // 2)
    if chip_x + total_chip_w > chip_band_end:
        chip_x = max(margin, chip_band_end - total_chip_w)

    for (key, label, on), chip_w in zip(chip_defs, chip_sizes):
        x2 = chip_x + chip_w
        fill = CHIP_ON if on else CHIP_OFF
        cv2.rectangle(panel, (chip_x, chip_y), (x2, chip_y + chip_h), fill, -1)
        cv2.rectangle(panel, (chip_x, chip_y), (x2, chip_y + chip_h), CHIP_BORDER, max(1, int(round(scale))))
        cv2.putText(
            panel, label, (chip_x + pad_x, chip_y + int(20 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, font_chip, CHIP_TEXT, thick_chip, cv2.LINE_AA,
        )
        session.hit_regions.append(HitRegion(key, (chip_x, chip_y, x2, chip_y + chip_h)))
        chip_x = x2 + chip_gap

    return panel


def _index_annotations_by_frame(df: pd.DataFrame) -> dict:
    """Pre-group annotation rows by frame for O(1) lookup during playback."""
    return {int(fid): group for fid, group in df.groupby("frame", sort=False)}


def _draw_overlays(
    display_frame: np.ndarray,
    frame_df: Optional[pd.DataFrame],
    columns,
    state: ViewerState,
    color_cache: dict,
) -> None:
    """Draw bboxes and labels on the upscaled display frame."""
    if frame_df is None or frame_df.empty:
        return
    h, w = display_frame.shape[:2]
    line_scale = max(1.0, w / REF_DISPLAY_WIDTH)
    thickness = max(2, int(round(2.5 * line_scale)))
    font = 0.55 * line_scale
    font_thick = max(2, int(round(2.0 * line_scale)))

    for track_id, track_group in frame_df.groupby("track", sort=False):
        x1 = builtins.int(track_group["x1"].iloc[0] * w)
        y1 = builtins.int(track_group["y1"].iloc[0] * h)
        x2 = builtins.int(track_group["x2"].iloc[0] * w)
        y2 = builtins.int(track_group["y2"].iloc[0] * h)
        cache_key = ("t", track_id)
        if cache_key not in color_cache:
            color_cache[cache_key] = ColorHash(str(track_id)).rgb
        track_color = color_cache[cache_key]

        if state.show_bboxes:
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), track_color, thickness)

        if state.show_track_ids:
            track_text = str(track_id)
            (_tw, th), _ = cv2.getTextSize(track_text, cv2.FONT_HERSHEY_SIMPLEX, font, font_thick)
            pad = int(4 * line_scale)
            text_y = max(y1 - int(8 * line_scale), th + pad + int(4 * line_scale))
            if text_y < int(24 * line_scale):
                text_y = y2 + int(26 * line_scale)
            _draw_badge(
                display_frame, track_text, x2, text_y, track_color,
                font=font, font_thick=font_thick, line_scale=line_scale, align="right",
            )

        if state.show_labels:
            for i, line in enumerate(_display_lines_for_track(track_group, columns, state.label_mode)[:2]):
                text_y = y1 - int(12 * line_scale) - i * int(28 * line_scale)
                if text_y < int(24 * line_scale):
                    text_y = y2 + int(26 * line_scale) + i * int(28 * line_scale)
                line_key = ("l", line)
                if line_key not in color_cache:
                    color_cache[line_key] = ColorHash(line).rgb
                _draw_badge(
                    display_frame, line, x1, text_y, color_cache[line_key],
                    font=font, font_thick=font_thick, line_scale=line_scale, align="left",
                )


def _compose_display(display_frame: np.ndarray, panel: np.ndarray) -> Tuple[np.ndarray, int]:
    """Stack upscaled video (with overlays) and legend panel."""
    return np.vstack([display_frame, panel]), display_frame.shape[0]


def _canvas_dimensions(display_width: int) -> Tuple[int, int]:
    """Fixed display canvas so the OpenCV window never resizes between clips."""
    video_h = int(round(display_width * 9 / 16))
    return display_width, video_h + _panel_height(display_width)


def _scale_hit_regions(hit_regions: List[HitRegion], scale: float) -> None:
    if scale == 1.0:
        return
    for region in hit_regions:
        x1, y1, x2, y2 = region.rect
        region.rect = (
            int(round(x1 * scale)),
            int(round(y1 * scale)),
            int(round(x2 * scale)),
            int(round(y2 * scale)),
        )


def _apply_toggle(key: str, state: ViewerState) -> None:
    mapping = {
        "bboxes": lambda: setattr(state, "show_bboxes", not state.show_bboxes),
        "labels": lambda: setattr(state, "show_labels", not state.show_labels),
        "track_ids": lambda: setattr(state, "show_track_ids", not state.show_track_ids),
        "ann_ground": lambda: setattr(state, "label_mode", "ground"),
        "ann_1": lambda: setattr(state, "label_mode", "1"),
        "ann_2": lambda: setattr(state, "label_mode", "2"),
        "ann_3": lambda: setattr(state, "label_mode", "3"),
    }
    fn = mapping.get(key)
    if fn:
        fn()


def _hit_test(session: ViewerSession, x: int, y: int) -> Optional[str]:
    panel_top = session.panel_top_y or session.display_video_height
    if y < panel_top:
        return None
    py = y - panel_top
    for region in session.hit_regions:
        x1, y1, x2, y2 = region.rect
        if x1 <= x <= x2 and y1 <= py <= y2:
            return region.key
    return None


def _resolve_mouse_hit(session: ViewerSession, x: int, y: int, window_name: str, canvas_w: int, canvas_h: int) -> Optional[str]:
    """Hit-test using image coords; fall back to window-space mapping when needed."""
    key = _hit_test(session, x, y)
    if key is not None:
        return key
    try:
        rx, ry, rw, rh = cv2.getWindowImageRect(window_name)
        if rw <= 0 or rh <= 0:
            return None
        if not (rx <= x < rx + rw and ry <= y < ry + rh):
            return None
        ix = int(round((x - rx) * canvas_w / rw))
        iy = int(round((y - ry) * canvas_h / rh))
        ix = max(0, min(ix, canvas_w - 1))
        iy = max(0, min(iy, canvas_h - 1))
        if ix == x and iy == y:
            return None
        return _hit_test(session, ix, iy)
    except cv2.error:
        return None


class DatasetViewer:
    """Single-window viewer; switches clips without recreating the OpenCV window."""

    def __init__(
        self,
        playlist: List[ClipRecord],
        *,
        start_index: int = 0,
        display_width: int = DISPLAY_PRESETS["4k"],
        start_frame: int = 0,
        initial_speed: float = 1.0,
    ):
        self.playlist = playlist
        self.display_width = display_width
        self.start_frame = start_frame
        self.session = ViewerSession(
            playlist=playlist,
            clip_index=start_index,
            display_width=display_width,
            state=ViewerState(playback_speed=max(0.25, float(initial_speed))),
        )
        self.cap: Optional[cv2.VideoCapture] = None
        self.df: Optional[pd.DataFrame] = None
        self.ann_by_frame: dict = {}
        self.color_cache: dict = {}
        self.fps = float(config.FPS)
        self.total_frames = 0
        self.frame_index = 0
        self._last_frame_slider = 0
        self._pending_clip_index: Optional[int] = None
        self._pending_mouse_click: Optional[Tuple[int, int]] = None
        self._canvas_w, self._canvas_h = _canvas_dimensions(display_width)
        self._play_clock_t0: Optional[float] = None
        self._play_clock_frame0: int = 0
        self._paused_composite: Optional[np.ndarray] = None
        self._paused_render_key: Optional[tuple] = None
        self._frame_intervals: Deque[float] = deque(maxlen=30)
        self._last_frame_shown_t: Optional[float] = None
        self._window_ready = False

    def _overlay_state_key(self) -> tuple:
        st = self.session.state
        return (
            self.session.clip_index,
            self.frame_index,
            st.show_bboxes,
            st.show_labels,
            st.show_track_ids,
            st.label_mode,
            st.paused,
            st.playback_speed,
        )

    def _clear_playback_clock(self) -> None:
        self._play_clock_t0 = None

    def _sync_playback_clock(self) -> None:
        self._play_clock_t0 = time.perf_counter()
        self._play_clock_frame0 = self.frame_index

    def _ensure_window(self) -> None:
        if self._window_ready:
            return
        cv2.startWindowThread()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, self._canvas_w, self._canvas_h)
        cv2.createTrackbar("frame", WINDOW_NAME, 0, 1, lambda _x: None)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
        self._window_ready = True

    def _on_mouse(self, event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # Queue only — never touch viewer state or OpenCV GUI APIs from this callback.
        self._pending_mouse_click = (x, y)

    def _process_pending_mouse(self) -> None:
        if self._pending_mouse_click is None:
            return
        x, y = self._pending_mouse_click
        self._pending_mouse_click = None
        key = _resolve_mouse_hit(self.session, x, y, WINDOW_NAME, self._canvas_w, self._canvas_h)
        if key == "prev":
            self._request_clip(self.session.clip_index - 1)
        elif key == "next":
            self._request_clip(self.session.clip_index + 1)
        elif key == "play_pause":
            self.session.state.paused = not self.session.state.paused
        elif key:
            _apply_toggle(key, self.session.state)

    def _request_clip(self, new_index: int) -> None:
        new_index = max(0, min(new_index, len(self.playlist) - 1))
        if new_index != self.session.clip_index:
            self._pending_clip_index = new_index

    def _apply_pending_clip(self) -> bool:
        """Switch clips from the main loop (never from mouse/keyboard callbacks)."""
        if self._pending_clip_index is None:
            return False
        new_index = self._pending_clip_index
        self._pending_clip_index = None
        if new_index == self.session.clip_index:
            return False
        self.session.clip_index = new_index
        self._load_clip(reset_frame=True)
        return True

    def _load_clip(self, *, reset_frame: bool) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        clip = self.playlist[self.session.clip_index]
        self.df = pd.read_csv(clip.label_path)
        self.ann_by_frame = _index_annotations_by_frame(self.df)
        self.color_cache = {}
        self._paused_composite = None
        self._paused_render_key = None
        self.cap = cv2.VideoCapture(clip.video_path)
        if not self.cap.isOpened():
            print(f"Could not open {clip.video_path}")
            return

        self.fps = float(config.FPS)
        self.total_frames = builtins.int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        max_frame = max(self.total_frames - 1, 0)
        native_w = builtins.int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        native_h = builtins.int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.session.native_size = f"{native_w}x{native_h}"
        if native_w > WORKING_WIDTH or native_h > WORKING_HEIGHT:
            self.session.native_size += f"→{WORKING_WIDTH}x{WORKING_HEIGHT}"
        self.session.shown_fps = 0.0
        self._frame_intervals.clear()
        self._last_frame_shown_t = None

        if reset_frame:
            self.frame_index = max(0, min(self.start_frame, max_frame))
            self.start_frame = 0
        else:
            self.frame_index = max(0, min(self.frame_index, max_frame))

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
        self._last_frame_slider = self.frame_index

        if self._window_ready:
            cv2.setTrackbarMax("frame", WINDOW_NAME, max_frame)
            cv2.setTrackbarPos("frame", WINDOW_NAME, self.frame_index)

        self._clear_playback_clock()

        tag = " [IAA]" if clip.is_holdout else ""
        print(
            f"Clip [{self.session.clip_index + 1}/{len(self.playlist)}] {clip.stem}{tag}  "
            f"density={clip.density:.2f}  native={self.session.native_size}"
        )
        if clip.density >= 20:
            print(
                "  note: high annotation density → more overlay work, shown FPS may drop below 25"
            )

    def _handle_key(self, key: int) -> bool:
        """Return False to quit."""
        st = self.session.state
        clip = self.playlist[self.session.clip_index]
        if key == ord(" "):
            st.paused = not st.paused
        elif key in (ord("+"), ord("=")):
            st.playback_speed = min(8.0, st.playback_speed * 1.25)
        elif key in (ord("-"), ord("_")):
            st.playback_speed = max(0.25, st.playback_speed / 1.25)
        elif key == ord("t"):
            st.show_bboxes = not st.show_bboxes
        elif key == ord("l"):
            st.show_labels = not st.show_labels
        elif key == ord("i"):
            st.show_track_ids = not st.show_track_ids
        elif key == ord("n"):
            self._request_clip(self.session.clip_index + 1)
        elif key == ord("p"):
            self._request_clip(self.session.clip_index - 1)
        elif key == ord("q"):
            return False
        elif clip.is_holdout:
            if key == ord("g"):
                st.label_mode = "ground"
            elif key in (ord("1"), ord("2"), ord("3")):
                st.label_mode = chr(key)
        return True

    def _render_composite(self, native: np.ndarray, ann_index: int) -> np.ndarray:
        st = self.session.state
        # Normalize 2688 (etc.) → 1080p working size so display/overlay cost matches 1920 sources.
        work = _normalize_to_1080p(native)
        display_frame, _ = _upscale_frame(work, self.display_width)
        frame_df = self.ann_by_frame.get(ann_index)
        columns = self.df.columns if self.df is not None else []
        _draw_overlays(display_frame, frame_df, columns, st, self.color_cache)
        panel = render_bottom_panel(
            self.session,
            self.playlist[self.session.clip_index],
            frame_index=ann_index,
            total_frames=self.total_frames,
            target_fps=float(config.FPS),
        )
        composite, self.session.display_video_height = _compose_display(display_frame, panel)
        panel_top = self.session.display_video_height
        composite, fit_scale = _fit_to_canvas(composite, self._canvas_w, self._canvas_h)
        if fit_scale != 1.0:
            _scale_hit_regions(self.session.hit_regions, fit_scale)
            panel_top = int(round(panel_top * fit_scale))
        self.session.panel_top_y = panel_top
        return composite

    def _note_frame_shown(self) -> None:
        """Update rolling estimate of how many frames/sec are actually displayed."""
        now = time.perf_counter()
        if self._last_frame_shown_t is not None:
            dt = now - self._last_frame_shown_t
            if dt > 1e-4:
                self._frame_intervals.append(dt)
        self._last_frame_shown_t = now
        if self._frame_intervals:
            avg = sum(self._frame_intervals) / len(self._frame_intervals)
            self.session.shown_fps = (1.0 / avg) if avg > 0 else 0.0

    def run(self) -> None:
        self._ensure_window()
        self._load_clip(reset_frame=True)
        target_fps = float(config.FPS)
        frame_dt = 1.0 / target_fps

        while True:
            if self._apply_pending_clip():
                continue

            if self.cap is None or not self.cap.isOpened() or self.df is None:
                if self.session.clip_index + 1 < len(self.playlist):
                    self._request_clip(self.session.clip_index + 1)
                    continue
                break

            frame_slider = cv2.getTrackbarPos("frame", WINDOW_NAME)
            if frame_slider != self._last_frame_slider:
                # User moved the seek bar — jump there and pause.
                self.frame_index = frame_slider
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
                self._last_frame_slider = frame_slider
                self.session.state.paused = True
                self._clear_playback_clock()
                self._paused_composite = None
                self._paused_render_key = None
                self._frame_intervals.clear()
                self._last_frame_shown_t = None
                self.session.shown_fps = 0.0

            st = self.session.state
            max_frame = max(self.total_frames - 1, 0)
            # Soft target: sleep leftover time toward ~25 fps; never skip frames.
            target_dt = frame_dt / max(st.playback_speed, 0.25)

            if st.paused:
                self._clear_playback_clock()
                self._last_frame_shown_t = None
                render_key = self._overlay_state_key()
                if self._paused_composite is None or self._paused_render_key != render_key:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
                    ret, native = self.cap.read()
                    if not ret:
                        if self.session.clip_index + 1 < len(self.playlist):
                            self._request_clip(self.session.clip_index + 1)
                            continue
                        break
                    self._paused_composite = self._render_composite(native, self.frame_index)
                    self._paused_render_key = render_key
                cv2.imshow(WINDOW_NAME, self._paused_composite)
                wait_ms = 40
            else:
                # Sequential decode only — never seek while playing (seeking is ~200ms/frame).
                self._paused_composite = None
                self._paused_render_key = None
                if self._play_clock_t0 is None:
                    # Align decoder with current frame after pause / scrub / clip load.
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
                    self._sync_playback_clock()
                    self._frame_intervals.clear()
                    self._last_frame_shown_t = None

                loop_t0 = time.perf_counter()
                ret, native = self.cap.read()
                if not ret:
                    if self.session.clip_index + 1 < len(self.playlist):
                        self._request_clip(self.session.clip_index + 1)
                        continue
                    break

                ann_index = self.frame_index
                composite = self._render_composite(native, ann_index)
                cv2.imshow(WINDOW_NAME, composite)
                self._note_frame_shown()

                self.frame_index += 1
                # Keep trackbar in sync with frame_index so we don't mis-detect a scrub and auto-pause.
                track_pos = builtins.int(_clip_frame_id(self.frame_index, max_frame))
                cv2.setTrackbarPos("frame", WINDOW_NAME, track_pos)
                self._last_frame_slider = track_pos

                # Approximate 25 fps: wait only leftover budget; if work took longer, shown FPS drops.
                elapsed = time.perf_counter() - loop_t0
                wait_ms = max(1, int(round((target_dt - elapsed) * 1000)))

            key = cv2.waitKey(wait_ms) & 0xFF

            self._process_pending_mouse()
            if self._apply_pending_clip():
                continue

            if key == 255:
                continue
            if key == ord("b"):
                self.frame_index = min(self.frame_index + 500, max_frame)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_index)
                cv2.setTrackbarPos("frame", WINDOW_NAME, self.frame_index)
                self._last_frame_slider = self.frame_index
                self._clear_playback_clock()
                self._paused_composite = None
                self._paused_render_key = None
                self._frame_intervals.clear()
                self._last_frame_shown_t = None
                self.session.shown_fps = 0.0
                continue
            if not self._handle_key(key):
                break
            if self._apply_pending_clip():
                continue

        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Interactive dataset viewer.")
    parser.add_argument("--videos", type=str, default=config.VIDEOS_DIR)
    parser.add_argument("--annotations", type=str, default=config.ANNOTATIONS_DIR)
    parser.add_argument("--manifest", type=str, default=config.MANIFEST_PATH)
    parser.add_argument("--video-id", type=int, default=None, help="Start at this clip in the playlist.")
    parser.add_argument("--stem", type=str, default=None, help="View only this stem.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--playback-speed", type=float, default=1.0, help="1.0 ≈ real-time at 25 fps target (all frames shown).")
    parser.add_argument(
        "--resolution",
        choices=tuple(DISPLAY_PRESETS),
        default="4k",
        help="Display preset: 1080p (1920 px wide) or 4k (3840 px). Target playback is 25 fps.",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=None,
        help="Override display width in pixels (advanced; supersedes --resolution).",
    )
    args = parser.parse_args()

    display_width = args.display_width if args.display_width is not None else DISPLAY_PRESETS[args.resolution]

    manifest = filename_utils.load_manifest(args.manifest)
    playlist = build_playlist(manifest, args.annotations, args.videos, only_stem=args.stem)
    if not playlist:
        raise SystemExit("No clips with matching MP4 and CSV found.")

    start_idx = 0 if args.stem else playlist_start_index(playlist, args.video_id)

    if args.display_width is None:
        display_label = f"{args.resolution} ({display_width}px)"
    else:
        display_label = f"custom ({display_width}px)"
    print(f"Display: {display_label}")
    print(f"Playlist: {len(playlist)} clips (holdout 092-101 first, then density, then length)")
    for rank, clip in enumerate(playlist[:12], 1):
        tag = " IAA" if clip.is_holdout else ""
        print(f"  {rank:>2}. {clip.stem}{tag}  density={clip.density:.2f}  frames={clip.unique_frames}")
    if len(playlist) > 12:
        print(f"  ... ({len(playlist) - 12} more)")

    DatasetViewer(
        playlist,
        start_index=start_idx,
        display_width=max(960, display_width),
        start_frame=args.start_frame,
        initial_speed=args.playback_speed,
    ).run()


if __name__ == "__main__":
    main()
