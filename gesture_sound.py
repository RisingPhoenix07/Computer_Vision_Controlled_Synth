import math
import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import pygame
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- Settings ---
CAMERA_INDEX = 0
MIRROR_VIEW = True
CHORD_HAND = "Left"
CONTROL_HAND = "Right"

SAMPLE_RATE = 44100
MIN_GESTURE_CONFIDENCE = 0.50

# Debounce thresholds (frames)
CHORD_STABLE_FRAMES = 4
MINOR_STABLE_FRAMES = 3
SUSTAIN_STABLE_FRAMES = 3
CONTROL_STABLE_FRAMES = 6
COOLDOWN_SEC = 0.12

# Left-hand vertical threshold to prolong/sustain (0.0 = top, 1.0 = bottom)
SUSTAIN_Y = 0.42
SUSTAIN_DEADBAND = 0.03
SUSTAIN_RELEASE_MS = 500

# Right-hand vertical zones for octaves (0.0 = top, 1.0 = bottom)
OCT_HIGH_Y = 0.36
OCT_LOW_Y = 0.66
OCT_DEADBAND = 0.03

# Chord finger patterns: (Thumb, Index, Middle, Ring, Pinky)
CHORD_SPECS: list[tuple[str, tuple[bool, bool, bool, bool, bool], str]] = [
    ("C", (True, False, False, False, False), "T"),
    ("D", (False, True, False, False, False), "I"),
    ("E", (True, False, True, False, False), "T+M"),
    ("F", (True, True, True, False, False), "T+I+M"),
    ("G", (True, False, True, True, False), "T+M+R"),
    ("A", (True, False, True, False, True), "T+M+P"),
    ("B", (True, False, False, False, True), "T+P"),
]
CHORD_PATTERNS: dict[tuple[bool, bool, bool, bool, bool], str] = {
    pattern: root for root, pattern, _ in CHORD_SPECS
}
ROOT_TO_PATTERN: dict[str, tuple[bool, bool, bool, bool, bool]] = {
    root: pattern for root, pattern, _ in CHORD_SPECS
}

NOTE_OFFSETS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FINGER_LABELS = ("T", "I", "M", "R", "P")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm arch
]


# --- Warm Polyphonic Chord Synth + Seamless Sustain Loop ---
def midi_to_hz(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def synthesize_chord(
    freqs: list[float],
    sample_rate: int,
    channels: int,
    duration: float = 1.6,
) -> pygame.mixer.Sound:
    t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.zeros_like(t)

    for f in freqs:
        voice = (
            1.00 * np.sin(2.0 * np.pi * f * t)
            + 0.28 * np.sin(2.0 * np.pi * (f * 2.0) * t) * np.exp(-t * 2.4)
            + 0.10 * np.sin(2.0 * np.pi * (f * 3.0) * t) * np.exp(-t * 4.5)
            + 0.22 * np.sin(2.0 * np.pi * (f + 0.45) * t)
        )
        signal += voice

    signal /= max(len(freqs) * 1.45, 1.0)
    envelope = (1.0 - np.exp(-t * 60.0)) * np.exp(-t * 2.1)
    fade_len = min(int(sample_rate * 0.06), len(t))
    if fade_len > 0:
        envelope[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    pcm = (np.clip(signal * envelope * 0.85, -1.0, 1.0) * 32767).astype(np.int16)
    if channels == 2:
        pcm = np.column_stack((pcm, pcm))
    return pygame.mixer.Sound(buffer=np.ascontiguousarray(pcm).tobytes())


def synthesize_sustain_loop(
    freqs: list[float],
    sample_rate: int,
    channels: int,
    loop_duration: float = 2.0,
    xfade_duration: float = 0.35,
) -> pygame.mixer.Sound:
    loop_len = int(sample_rate * loop_duration)
    xfade_len = int(sample_rate * xfade_duration)
    total_len = loop_len + xfade_len
    t = np.linspace(0.0, total_len / sample_rate, total_len, endpoint=False)
    raw = np.zeros_like(t)

    for f in freqs:
        voice = (
            1.00 * np.sin(2.0 * np.pi * f * t)
            + 0.16 * np.sin(2.0 * np.pi * (f * 2.0) * t)
            + 0.18 * np.sin(2.0 * np.pi * (f + 0.35) * t)
        )
        raw += voice

    raw /= max(len(freqs) * 1.35, 1.0)

    # Equal-power crossfade tail into head for a seamless, click-free loop
    theta = np.linspace(0.0, 0.5 * np.pi, xfade_len, endpoint=False)
    looped = raw[:loop_len].copy()
    looped[:xfade_len] = (
        raw[:xfade_len] * np.sin(theta)
        + raw[loop_len:total_len] * np.cos(theta)
    )

    # Level-matched to catch the decaying attack without jumping louder
    pcm = (np.clip(looped * 0.42, -1.0, 1.0) * 32767).astype(np.int16)
    if channels == 2:
        pcm = np.column_stack((pcm, pcm))
    return pygame.mixer.Sound(buffer=np.ascontiguousarray(pcm).tobytes())


def build_chord_banks() -> tuple[
    dict[tuple[str, bool, int], pygame.mixer.Sound],
    dict[tuple[str, bool, int], pygame.mixer.Sound],
]:
    mixer_info = pygame.mixer.get_init()
    sample_rate, _, channels = mixer_info if mixer_info else (SAMPLE_RATE, -16, 2)

    attacks: dict[tuple[str, bool, int], pygame.mixer.Sound] = {}
    sustains: dict[tuple[str, bool, int], pygame.mixer.Sound] = {}
    for octave in (3, 4, 5):
        c_midi = 12 * (octave + 1)  # C3=48, C4=60, C5=72
        for root, offset in NOTE_OFFSETS.items():
            root_midi = c_midi + offset
            for is_minor in (False, True):
                third = 3 if is_minor else 4
                freqs = [
                    midi_to_hz(root_midi),
                    midi_to_hz(root_midi + third),
                    midi_to_hz(root_midi + 7),
                ]
                key = (root, is_minor, octave)
                attacks[key] = synthesize_chord(freqs, sample_rate, channels)
                sustains[key] = synthesize_sustain_loop(freqs, sample_rate, channels)
    return attacks, sustains


# --- Hand Geometry & Gesture Helpers ---
def get_finger_states(landmarks, aspect: float) -> tuple[bool, bool, bool, bool, bool]:
    def dist(i: int, j: int) -> float:
        dx = (landmarks[i].x - landmarks[j].x) * aspect
        dy = landmarks[i].y - landmarks[j].y
        return math.hypot(dx, dy)

    palm_width = max(dist(5, 17), 1e-6)
    thumb = (
        dist(4, 17) > dist(3, 17) * 1.10
        and dist(4, 5) > 0.35 * palm_width
    )
    index = dist(0, 8) > dist(0, 6) * 1.12
    middle = dist(0, 12) > dist(0, 10) * 1.12
    ring = dist(0, 16) > dist(0, 14) * 1.12
    pinky = dist(0, 20) > dist(0, 18) * 1.12
    return (thumb, index, middle, ring, pinky)


def hand_center_y(landmarks) -> float:
    return 0.5 * (landmarks[0].y + landmarks[9].y)


def is_open_palm(hand: dict) -> bool:
    return hand["gesture"] == "Open_Palm" or all(hand["fingers"])


def is_thumb_up(hand: dict) -> bool:
    if hand["gesture"] == "Thumb_Up":
        return True
    lm = hand["landmarks"]
    return hand["fingers"] == (True, False, False, False, False) and (lm[4].y < lm[2].y - 0.04)


def is_fist(hand: dict) -> bool:
    if is_thumb_up(hand) or hand["gesture"] == "Thumb_Down":
        return False
    if hand["gesture"] == "Closed_Fist":
        return True
    lm = hand["landmarks"]
    thumb_pointing_down = hand["fingers"] == (True, False, False, False, False) and (
        lm[4].y > lm[2].y + 0.04
    )
    if thumb_pointing_down:
        return False
    return not any(hand["fingers"][1:])


def update_octave(current_oct: int, y: float) -> int:
    if current_oct == 5:
        if y > OCT_LOW_Y + OCT_DEADBAND:
            return 3
        if y > OCT_HIGH_Y + OCT_DEADBAND:
            return 4
        return 5
    if current_oct == 4:
        if y < OCT_HIGH_Y - OCT_DEADBAND:
            return 5
        if y > OCT_LOW_Y + OCT_DEADBAND:
            return 3
        return 4
    if y < OCT_HIGH_Y - OCT_DEADBAND:
        return 5
    if y < OCT_LOW_Y - OCT_DEADBAND:
        return 4
    return 3


def update_sustain(current_sustain: bool, y: float) -> bool:
    if current_sustain:
        return y < SUSTAIN_Y + SUSTAIN_DEADBAND
    return y < SUSTAIN_Y - SUSTAIN_DEADBAND


def parse_hands(res, aspect: float) -> dict[str, dict | None]:
    hands: dict[str, dict | None] = {"Left": None, "Right": None}
    if res is None:
        return hands

    for idx, landmarks in enumerate(res.hand_landmarks):
        if idx >= len(res.handedness) or not res.handedness[idx]:
            continue
        label = res.handedness[idx][0].category_name
        h_score = res.handedness[idx][0].score
        if label not in hands:
            continue

        prev = hands[label]
        if prev is not None and prev["h_score"] >= h_score:
            continue

        gesture = "None"
        if idx < len(res.gestures) and res.gestures[idx]:
            top = res.gestures[idx][0]
            if top.score >= MIN_GESTURE_CONFIDENCE:
                gesture = top.category_name

        hands[label] = {
            "landmarks": landmarks,
            "h_score": h_score,
            "gesture": gesture,
            "fingers": get_finger_states(landmarks, aspect),
        }
    return hands


# --- Vector Hand Icon & Overlay Drawing ---
def _pt(x: float, y: float) -> tuple[int, int]:
    return (int(round(x)), int(round(y)))


def draw_centered_text(
    frame: np.ndarray,
    text: str,
    cx: float,
    baseline_y: float,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(
        frame,
        text,
        _pt(cx - tw / 2.0, baseline_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_hand_icon(
    frame: np.ndarray,
    cx: float,
    cy: float,
    size: float,
    fingers: tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False),
    thumb_on_right: bool = True,
    mode: str = "fingers",
    active_color: tuple[int, int, int] = (0, 255, 145),
    palm_color: tuple[int, int, int] = (180, 185, 195),
    dim_color: tuple[int, int, int] = (82, 86, 96),
) -> None:
    """Draws a crisp mini hand icon (no font/emoji dependencies)."""
    s = size / 42.0
    d = 1.0 if thumb_on_right else -1.0
    stroke = max(2, int(round(3.4 * s)))
    cap_r = max(1, int(round(stroke / 2.0)))
    outline = (18, 20, 24)

    if mode == "thumb_up":
        px = cx - 2.0 * d * s
        py = cy + 6.0 * s
        t_base = _pt(px + 5.0 * d * s, py - 4.5 * s)
        t_tip = _pt(px + 6.5 * d * s, py - 17.5 * s)
        cv2.line(frame, t_base, t_tip, outline, stroke + 2, cv2.LINE_AA)
        cv2.line(frame, t_base, t_tip, active_color, stroke, cv2.LINE_AA)
        cv2.circle(frame, t_tip, cap_r, active_color, -1, cv2.LINE_AA)
        x1, y1 = int(round(px - 8.0 * s)), int(round(py - 5.5 * s))
        x2, y2 = int(round(px + 8.0 * s)), int(round(py + 8.0 * s))
        cv2.rectangle(frame, (x1, y1), (x2, y2), palm_color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), outline, 1, cv2.LINE_AA)
        for row_y in (py - 1.5 * s, py + 2.0 * s, py + 5.0 * s):
            cv2.line(
                frame,
                _pt(px - 7.0 * d * s, row_y),
                _pt(px + 1.0 * d * s, row_y),
                outline,
                1,
                cv2.LINE_AA,
            )
        return

    px = cx - 3.0 * d * s
    py = cy + 8.0 * s

    finger_specs = (
        (1, 7.5, 13.5),   # Index
        (2, 2.5, 16.5),   # Middle
        (3, -2.5, 14.5),  # Ring
        (4, -7.5, 11.0),  # Pinky
    )
    base_y = py - 6.0 * s
    for idx, x_off, length in finger_specs:
        bx = px + x_off * d * s
        if fingers[idx]:
            p0 = _pt(bx, base_y)
            p1 = _pt(bx, base_y - length * s)
            cv2.line(frame, p0, p1, outline, stroke + 2, cv2.LINE_AA)
            cv2.line(frame, p0, p1, active_color, stroke, cv2.LINE_AA)
            cv2.circle(frame, p1, cap_r, active_color, -1, cv2.LINE_AA)
        else:
            p0 = _pt(bx, base_y + 1.0 * s)
            p1 = _pt(bx, base_y - 3.0 * s)
            cv2.line(frame, p0, p1, dim_color, stroke, cv2.LINE_AA)

    x1, y1 = int(round(px - 9.5 * s)), int(round(py - 6.0 * s))
    x2, y2 = int(round(px + 9.5 * s)), int(round(py + 8.0 * s))
    cv2.rectangle(frame, (x1, y1), (x2, y2), palm_color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), outline, 1, cv2.LINE_AA)

    t_base = _pt(px + 8.5 * d * s, py + 2.0 * s)
    if fingers[0]:
        t_tip = _pt(px + 17.5 * d * s, py - 5.5 * s)
        cv2.line(frame, t_base, t_tip, outline, stroke + 2, cv2.LINE_AA)
        cv2.line(frame, t_base, t_tip, active_color, stroke, cv2.LINE_AA)
        cv2.circle(frame, t_tip, cap_r, active_color, -1, cv2.LINE_AA)
    else:
        t_tip = _pt(px + 1.0 * d * s, py + 0.5 * s)
        cv2.line(frame, t_base, t_tip, outline, stroke + 1, cv2.LINE_AA)
        cv2.line(frame, t_base, t_tip, dim_color, max(1, stroke - 1), cv2.LINE_AA)


def draw_hand(
    frame: np.ndarray,
    landmarks,
    color: tuple[int, int, int],
    label: str,
    mirror: bool,
) -> None:
    h, w, _ = frame.shape
    pts = [
        (int(((1.0 - lm.x) if mirror else lm.x) * w), int(lm.y * h))
        for lm in landmarks
    ]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)
    wx, wy = pts[0]
    cv2.putText(
        frame, label, (wx - 28, wy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA
    )


def draw_octave_guides(frame: np.ndarray, octave: int, control_side_right: bool) -> None:
    h, w, _ = frame.shape
    x1 = int(w * 0.75) if control_side_right else 10
    x2 = w - 10 if control_side_right else int(w * 0.25)
    tx = x2 - 60 if control_side_right else x1 + 8

    y_high = int(OCT_HIGH_Y * h)
    y_low = int(OCT_LOW_Y * h)
    cv2.line(frame, (x1, y_high), (x2, y_high), (130, 130, 130), 1, cv2.LINE_AA)
    cv2.line(frame, (x1, y_low), (x2, y_low), (130, 130, 130), 1, cv2.LINE_AA)

    for oct_num, yy in ((5, y_high - 12), (4, (y_high + y_low) // 2 + 6), (3, y_low + 24)):
        active = oct_num == octave
        color = (0, 235, 255) if active else (130, 130, 130)
        thick = 2 if active else 1
        cv2.putText(
            frame, f"OCT {oct_num}", (tx, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, thick, cv2.LINE_AA
        )


def draw_sustain_guide(
    frame: np.ndarray,
    sustaining: bool,
    chord_hand_y: float | None,
    chord_side_right: bool,
    paused: bool,
    show_guide: bool,
) -> None:
    h, w, _ = frame.shape
    x1 = int(w * 0.75) if chord_side_right else 10
    x2 = w - 10 if chord_side_right else int(w * 0.25)
    tx = x2 - 102 if chord_side_right else x1 + 6

    y_line = int(SUSTAIN_Y * h)
    active = (not paused) and sustaining
    line_color = (0, 235, 255) if active else (130, 130, 130)
    cv2.line(frame, (x1, y_line), (x2, y_line), line_color, 2 if active else 1, cv2.LINE_AA)

    label = "SUSTAIN ON" if active else "UP: SUSTAIN"
    cv2.putText(
        frame,
        label,
        (tx, y_line - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        line_color,
        2 if active else 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "NORMAL",
        (tx, y_line + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (145, 148, 158) if active else (195, 200, 210),
        1,
        cv2.LINE_AA,
    )

    if chord_hand_y is not None and not paused:
        bottom_limit = h - (118 if show_guide else 38)
        marker_x = x1 + 5 if chord_side_right else x2 - 5
        marker_y = int(np.clip(chord_hand_y * h, 90, bottom_limit))
        cv2.circle(frame, (marker_x, marker_y), 5, line_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (marker_x, marker_y), 6, (20, 20, 24), 1, cv2.LINE_AA)


def draw_chord_dock(
    frame: np.ndarray,
    active_state: tuple[str, bool, int] | None,
    is_minor: bool,
    is_sustaining: bool,
    chord_hand_name: str,
    paused: bool,
    mirror: bool,
) -> None:
    h, w, _ = frame.shape
    hotkey_h = 28
    dock_h = 84
    y1 = h - hotkey_h - dock_h
    y2 = h - hotkey_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y1), (w, y2), (16, 18, 24), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.line(frame, (0, y1), (w, y1), (60, 64, 76), 1)

    gap = 5
    margin = 8
    card_w = (w - 2 * margin - 6 * gap) // len(CHORD_SPECS)
    total_w = len(CHORD_SPECS) * card_w + (len(CHORD_SPECS) - 1) * gap
    start_x = (w - total_w) // 2
    thumb_right = (chord_hand_name == "Left") == mirror

    active_root = active_state[0] if active_state is not None else None
    accent = (100, 150, 255) if is_minor else (0, 255, 145)

    for idx, (root, pattern, hint) in enumerate(CHORD_SPECS):
        cx0 = start_x + idx * (card_w + gap)
        cx1 = cx0 + card_w
        cy0 = y1 + 4
        cy1 = y2 - 4
        is_active = (not paused) and (root == active_root)

        bg = (42, 62, 78) if (is_active and is_minor) else ((28, 72, 54) if is_active else (32, 35, 44))
        border = (0, 235, 255) if (is_active and is_sustaining) else (accent if is_active else (64, 68, 80))
        cv2.rectangle(frame, (cx0, cy0), (cx1, cy1), bg, -1)
        cv2.rectangle(frame, (cx0, cy0), (cx1, cy1), border, 2 if is_active else 1)

        chord_label = f"{root}{'m' if is_minor else ''}"
        label_color = accent if is_active else (220, 224, 232)
        cv2.putText(
            frame,
            chord_label,
            (cx0 + 6, cy0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            label_color,
            2 if is_active else 1,
            cv2.LINE_AA,
        )

        if is_active and is_sustaining:
            cv2.putText(
                frame,
                "HOLD",
                (cx1 - 35, cy0 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 235, 255),
                1,
                cv2.LINE_AA,
            )

        icon_size = min(38, max(26, card_w - 30))
        draw_hand_icon(
            frame,
            cx0 + card_w / 2.0,
            cy0 + 39.0,
            icon_size,
            fingers=pattern,
            thumb_on_right=thumb_right,
            mode="fingers",
            active_color=accent if is_active else (220, 255, 235),
            palm_color=(200, 210, 220) if is_active else (130, 136, 148),
            dim_color=(68, 72, 82),
        )
        draw_centered_text(
            frame,
            hint,
            cx0 + card_w / 2.0,
            cy1 - 5,
            0.35,
            (210, 220, 230) if is_active else (155, 160, 172),
            1,
        )


def draw_hud(
    frame: np.ndarray,
    chord_hand_name: str,
    left_fingers: tuple[bool, ...] | None,
    active_state: tuple[str, bool, int] | None,
    is_minor: bool,
    is_sustaining: bool,
    octave: int,
    paused: bool,
    muted: bool,
    wait_release: bool,
    mirror: bool,
    show_guide: bool,
) -> None:
    h, w, _ = frame.shape
    top_h = 84
    hotkey_h = 28

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, top_h), (16, 18, 24), -1)
    cv2.rectangle(overlay, (0, h - hotkey_h), (w, h), (16, 18, 24), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    thumb_right = (chord_hand_name == "Left") == mirror
    accent = (100, 150, 255) if is_minor else (0, 255, 145)
    ring_color = (0, 235, 255) if (not paused and is_sustaining and active_state is not None) else accent

    cv2.rectangle(frame, (10, 10), (68, 74), (32, 36, 46), -1)
    if paused:
        cv2.rectangle(frame, (10, 10), (68, 74), (60, 180, 255), 2)
        draw_hand_icon(
            frame, 26, 42, 24, thumb_on_right=mirror, mode="thumb_up", active_color=(0, 235, 145)
        )
        draw_hand_icon(
            frame, 52, 42, 24, thumb_on_right=not mirror, mode="thumb_up", active_color=(0, 235, 145)
        )
    elif active_state is not None:
        cv2.rectangle(frame, (10, 10), (68, 74), ring_color, 2)
        draw_hand_icon(
            frame,
            39,
            43,
            44,
            fingers=ROOT_TO_PATTERN[active_state[0]],
            thumb_on_right=thumb_right,
            active_color=accent,
            palm_color=(205, 212, 222),
        )
    elif left_fingers is not None:
        cv2.rectangle(frame, (10, 10), (68, 74), (95, 100, 112), 1)
        draw_hand_icon(
            frame,
            39,
            43,
            44,
            fingers=left_fingers,
            thumb_on_right=thumb_right,
            active_color=(215, 220, 230),
            palm_color=(128, 134, 146),
        )
    else:
        cv2.rectangle(frame, (10, 10), (68, 74), (65, 70, 82), 1)
        draw_hand_icon(
            frame,
            39,
            43,
            42,
            fingers=(False, False, False, False, False),
            thumb_on_right=thumb_right,
            palm_color=(82, 86, 98),
            dim_color=(60, 64, 74),
        )

    if paused:
        main_text = "PAUSED"
        main_color = (60, 180, 255)
        sub_text = "2x Thumbs Up"
    else:
        if active_state is not None:
            root, minor_flag, oct_num = active_state
            main_text = f"{root}{'m' if minor_flag else ''}  O{oct_num}"
        else:
            main_text = f"--  O{octave}"
        main_color = ring_color
        if muted:
            sub_text = "MUTED"
        elif wait_release:
            sub_text = "Release thumb"
        else:
            quality = "MINOR" if is_minor else "MAJOR"
            sub_text = f"{quality} + SUST" if is_sustaining else quality

    cv2.putText(frame, main_text, (76, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.78, main_color, 2, cv2.LINE_AA)
    cv2.putText(frame, sub_text, (76, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (212, 216, 224), 1, cv2.LINE_AA)

    if w >= 620:
        badge_w, gap = 72, 6
        ctrl_x0 = w - 166 - (3 * badge_w + 2 * gap)
        ctrl_thumb_right = not thumb_right
        badges = [
            ("FIST:MIN", (not paused) and is_minor, (100, 150, 255), "fist"),
            ("PAUSE", paused, (60, 180, 255), "palms"),
            ("RESUME", paused, (0, 235, 145), "thumbs"),
        ]
        for i, (lbl, lit, color, kind) in enumerate(badges):
            bx0 = ctrl_x0 + i * (badge_w + gap)
            bx1 = bx0 + badge_w
            cv2.rectangle(frame, (bx0, 10), (bx1, 74), (36, 40, 52) if not lit else (42, 52, 66), -1)
            cv2.rectangle(frame, (bx0, 10), (bx1, 74), color if lit else (66, 70, 82), 2 if lit else 1)

            if kind == "fist":
                draw_hand_icon(
                    frame,
                    bx0 + badge_w / 2.0,
                    34,
                    32,
                    fingers=(False, False, False, False, False),
                    thumb_on_right=ctrl_thumb_right,
                    palm_color=(195, 208, 225) if lit else (130, 136, 148),
                    dim_color=(65, 70, 82),
                )
            elif kind == "palms":
                ic = (60, 180, 255) if lit else (200, 210, 220)
                draw_hand_icon(
                    frame, bx0 + 20, 35, 24, fingers=(True,) * 5, thumb_on_right=mirror, active_color=ic
                )
                draw_hand_icon(
                    frame, bx0 + 52, 35, 24, fingers=(True,) * 5, thumb_on_right=not mirror, active_color=ic
                )
            else:
                ic = (0, 235, 145) if lit else (180, 205, 190)
                draw_hand_icon(frame, bx0 + 20, 35, 24, thumb_on_right=mirror, mode="thumb_up", active_color=ic)
                draw_hand_icon(frame, bx0 + 52, 35, 24, thumb_on_right=not mirror, mode="thumb_up", active_color=ic)

            draw_centered_text(frame, lbl, bx0 + badge_w / 2.0, 66, 0.36, color if lit else (185, 190, 200), 1)

    pill_w, pill_gap = 26, 4
    start_x = w - 156
    for i, lbl in enumerate(FINGER_LABELS):
        up = bool(left_fingers and left_fingers[i])
        bg = (0, 200, 115) if up else (52, 55, 64)
        tx = start_x + i * (pill_w + pill_gap)
        cv2.rectangle(frame, (tx, 20), (tx + pill_w, 54), bg, -1)
        draw_centered_text(frame, lbl, tx + pill_w / 2.0, 42, 0.48, (15, 15, 15) if up else (190, 195, 205), 1)
    draw_centered_text(frame, f"{chord_hand_name.upper()} HAND", start_x + 73, 70, 0.35, (170, 175, 188), 1)

    guide_state = "Hide" if show_guide else "Show"
    cv2.putText(
        frame,
        f"g: {guide_state} Guide  |  m: Mute  |  s: Swap Hands  |  q: Quit",
        (12, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (205, 210, 218),
        1,
        cv2.LINE_AA,
    )


def draw_pause_overlay(frame: np.ndarray, mirror: bool) -> None:
    h, w, _ = frame.shape
    box_w = min(360, w - 40)
    box_h = 136
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2 - 20
    x2 = x1 + box_w
    y2 = y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 180, 255), 2)

    draw_hand_icon(frame, x1 + 52, y1 + 68, 56, thumb_on_right=mirror, mode="thumb_up", active_color=(0, 240, 145))
    draw_hand_icon(frame, x2 - 52, y1 + 68, 56, thumb_on_right=not mirror, mode="thumb_up", active_color=(0, 240, 145))
    draw_centered_text(frame, "PAUSED", w / 2.0, y1 + 58, 0.95, (60, 180, 255), 2)
    draw_centered_text(frame, "Show BOTH THUMBS UP", w / 2.0, y1 + 88, 0.48, (225, 230, 238), 1)
    draw_centered_text(frame, "to resume playing", w / 2.0, y1 + 108, 0.46, (190, 198, 210), 1)


def load_model_path() -> str:
    local_path = "gesture_recognizer.task"
    if os.path.exists(local_path):
        return local_path
    print("Loading MediaPipe GestureRecognizer model...")
    return hf_hub_download(
        repo_id="litert-community/MediaPipe-GestureRecognizer",
        filename="gesture_recognizer.task",
    )


def main() -> None:
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)
    pygame.mixer.init()
    pygame.mixer.set_num_channels(12)

    chords, sustain_chords = build_chord_banks()
    model_path = load_model_path()

    state_lock = threading.Lock()
    latest_result = None

    def on_result(
        result: vision.GestureRecognizerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        nonlocal latest_result
        with state_lock:
            latest_result = result

    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=on_result,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}.")

    chord_hand_name = CHORD_HAND
    control_hand_name = CONTROL_HAND

    paused = False
    muted = False
    show_guide = True
    wait_thumbs_release = False

    octave = 4
    minor_candidate = False
    minor_streak = 0
    is_minor = False

    sustain_candidate = False
    sustain_streak = 0
    sustaining = False

    chord_candidate: str | None = None
    chord_streak = 0
    stable_chord: str | None = None

    pause_streak = 0
    resume_streak = 0

    active_state: tuple[str, bool, int] | None = None
    attack_handle: tuple[pygame.mixer.Channel, pygame.mixer.Sound] | None = None
    sustain_handle: tuple[pygame.mixer.Channel, pygame.mixer.Sound] | None = None
    last_play_time = 0.0
    last_ts = 0

    def stop_handle(
        handle: tuple[pygame.mixer.Channel, pygame.mixer.Sound] | None,
        fade_ms: int,
    ) -> None:
        if handle is None:
            return
        ch, snd = handle
        if ch.get_busy() and ch.get_sound() is snd:
            ch.fadeout(fade_ms)

    def fade_all(fade_ms: int = 120) -> None:
        nonlocal attack_handle, sustain_handle
        stop_handle(attack_handle, fade_ms)
        stop_handle(sustain_handle, fade_ms)
        attack_handle = None
        sustain_handle = None

    print("Ready! Raise your chord hand above the SUSTAIN line to prolong a chord.")

    try:
        with vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                ret, raw_frame = cap.read()
                if not ret:
                    break

                h, w, _ = raw_frame.shape
                aspect = w / max(h, 1)

                rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = int(time.monotonic() * 1000)
                if ts <= last_ts:
                    ts = last_ts + 1
                last_ts = ts
                recognizer.recognize_async(mp_image, ts)

                with state_lock:
                    res = latest_result

                hands = parse_hands(res, aspect)
                chord_hand = hands[chord_hand_name]
                control_hand = hands[control_hand_name]
                chord_hand_y = (
                    hand_center_y(chord_hand["landmarks"]) if chord_hand is not None else None
                )

                both_present = hands["Left"] is not None and hands["Right"] is not None
                both_palms = both_present and is_open_palm(hands["Left"]) and is_open_palm(hands["Right"])
                both_thumbs = both_present and is_thumb_up(hands["Left"]) and is_thumb_up(hands["Right"])

                if not paused:
                    pause_streak = pause_streak + 1 if both_palms else 0
                    if pause_streak >= CONTROL_STABLE_FRAMES:
                        paused = True
                        pause_streak = 0
                        resume_streak = 0
                        active_state = None
                        chord_candidate = None
                        chord_streak = 0
                        stable_chord = None
                        sustaining = False
                        sustain_candidate = False
                        sustain_streak = 0
                        fade_all(80)
                else:
                    resume_streak = resume_streak + 1 if both_thumbs else 0
                    if resume_streak >= CONTROL_STABLE_FRAMES:
                        paused = False
                        wait_thumbs_release = True
                        resume_streak = 0
                        pause_streak = 0

                if wait_thumbs_release and not both_thumbs and (
                    chord_hand is None or not is_thumb_up(chord_hand)
                ):
                    wait_thumbs_release = False

                if not paused:
                    if control_hand is not None:
                        octave = update_octave(octave, hand_center_y(control_hand["landmarks"]))
                        raw_minor = is_fist(control_hand)
                    else:
                        raw_minor = False

                    if raw_minor == minor_candidate:
                        minor_streak += 1
                    else:
                        minor_candidate = raw_minor
                        minor_streak = 1
                    if minor_streak >= MINOR_STABLE_FRAMES:
                        is_minor = minor_candidate

                    # Debounced sustain check on the chord hand's height
                    if chord_hand_y is not None:
                        raw_sustain = update_sustain(sustaining, chord_hand_y)
                        if raw_sustain == sustain_candidate:
                            sustain_streak += 1
                        else:
                            sustain_candidate = raw_sustain
                            sustain_streak = 1
                        if sustain_streak >= SUSTAIN_STABLE_FRAMES:
                            sustaining = sustain_candidate

                    detected_chord = (
                        CHORD_PATTERNS.get(chord_hand["fingers"])
                        if (chord_hand is not None and not both_palms and not wait_thumbs_release)
                        else None
                    )
                    if detected_chord == chord_candidate:
                        chord_streak += 1
                    else:
                        chord_candidate = detected_chord
                        chord_streak = 1
                    if chord_streak >= CHORD_STABLE_FRAMES:
                        stable_chord = chord_candidate

                    if stable_chord is None:
                        active_state = None
                        if sustain_handle is not None:
                            stop_handle(sustain_handle, SUSTAIN_RELEASE_MS)
                            sustain_handle = None
                        if chord_hand is None:
                            sustaining = False
                            sustain_candidate = False
                            sustain_streak = 0
                    else:
                        target_state = (stable_chord, is_minor, octave)
                        now = time.monotonic()
                        if muted or wait_thumbs_release:
                            if muted:
                                active_state = target_state
                        elif target_state != active_state:
                            if (now - last_play_time) >= COOLDOWN_SEC:
                                fade_all(120)
                                atk_snd = chords[target_state]
                                atk_ch = atk_snd.play()
                                attack_handle = (atk_ch, atk_snd) if atk_ch is not None else None
                                if sustaining:
                                    sus_snd = sustain_chords[target_state]
                                    sus_ch = sus_snd.play(loops=-1, fade_ms=180)
                                    sustain_handle = (sus_ch, sus_snd) if sus_ch is not None else None
                                active_state = target_state
                                last_play_time = now
                        else:
                            # Same chord held: engage or release looping sustain smoothly
                            if sustaining and sustain_handle is None:
                                sus_snd = sustain_chords[target_state]
                                sus_ch = sus_snd.play(loops=-1, fade_ms=240)
                                sustain_handle = (sus_ch, sus_snd) if sus_ch is not None else None
                            elif not sustaining and sustain_handle is not None:
                                stop_handle(sustain_handle, SUSTAIN_RELEASE_MS)
                                sustain_handle = None

                display = cv2.flip(raw_frame, 1) if MIRROR_VIEW else raw_frame.copy()
                control_on_right = (control_hand_name == "Right") == MIRROR_VIEW
                draw_octave_guides(display, octave, control_on_right)
                draw_sustain_guide(
                    display,
                    sustaining,
                    chord_hand_y,
                    not control_on_right,
                    paused,
                    show_guide,
                )

                if chord_hand is not None:
                    chord_color = (
                        (140, 140, 140)
                        if paused
                        else ((0, 235, 255) if (sustaining and active_state is not None) else (0, 255, 145))
                    )
                    tag = f"{chord_hand_name} (Hold)" if (sustaining and not paused) else f"{chord_hand_name} (Chord)"
                    draw_hand(display, chord_hand["landmarks"], chord_color, tag, MIRROR_VIEW)
                if control_hand is not None:
                    ctrl_color = (140, 140, 140) if paused else ((90, 120, 255) if is_minor else (255, 220, 0))
                    draw_hand(
                        display,
                        control_hand["landmarks"],
                        ctrl_color,
                        f"{control_hand_name} (Ctrl)",
                        MIRROR_VIEW,
                    )

                if paused:
                    draw_pause_overlay(display, MIRROR_VIEW)

                if show_guide:
                    draw_chord_dock(
                        display,
                        active_state,
                        is_minor,
                        sustaining,
                        chord_hand_name,
                        paused,
                        MIRROR_VIEW,
                    )

                draw_hud(
                    display,
                    chord_hand_name,
                    chord_hand["fingers"] if chord_hand is not None else None,
                    active_state,
                    is_minor,
                    sustaining,
                    octave,
                    paused,
                    muted,
                    wait_thumbs_release,
                    MIRROR_VIEW,
                    show_guide,
                )

                cv2.imshow("WebChords — Two-Hand Synth", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("m"):
                    muted = not muted
                    if muted:
                        fade_all(80)
                    else:
                        active_state = None
                elif key == ord("s"):
                    chord_hand_name, control_hand_name = control_hand_name, chord_hand_name
                    fade_all(80)
                    active_state = None
                    chord_candidate = None
                    stable_chord = None
                    sustaining = False
                    sustain_candidate = False
                    sustain_streak = 0
                elif key == ord("g"):
                    show_guide = not show_guide
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()