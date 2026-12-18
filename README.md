# Computer Vision Controlled Synth

A real-time, webcam-powered hand-tracking synthesizer built with **OpenCV**, **MediaPipe Tasks**, **NumPy**, and **pygame-ce**. Hold finger shapes in front of your laptop camera to play major/minor chords, shift octaves, sustain notes seamlessly, and view live visual gesture guides right on the video feed.

---

## Features

- **Two-Hand Polyphonic Chord Synth (`two_hand_chords.py`)**
  - Play **C, D, E, F, G, A, B** chords using custom finger combinations on your **left hand**
  - Raise your left hand above the sustain line to **prolong chords indefinitely** with a seamless, equal-power crossfaded pad loop
  - Raise or lower your **right hand** to switch between **Octave 3, 4, and 5**
  - Make a **fist** with your right hand to switch any active chord to **minor** (`Cm`–`Bm`)
  - Show **both open palms** to pause playback and **both thumbs up** to resume (with automatic release detection so your thumb doesn't re-trigger `C`)
  - Built-in **vector hand reference UI** (no emoji/font dependencies): live top-left preview, active chord dock, control badges, `T I M R P` finger-state pills, and height guide lines
  - Sends unmirrored frames to MediaPipe so `Left` / `Right` matches your actual hands while displaying a natural mirrored preview
- **Single-Hand Gesture Soundboard (`gesture_sound.py`)**
  - Recognizes 7 built-in MediaPipe gestures and triggers auto-generated `.wav` synth sounds in `sounds/`
  - Drop in your own `.mp3` or `.ogg` clips with matching filenames to override any sound
- **Zero-Asset Setup**
  - Synthesizes warm electric-piano style chords in memory with NumPy (harmonics + subtle detune)
  - Automatically downloads Google's `gesture_recognizer.task` model on first launch (or reuses a local copy in the project root)

---

## Tech Stack

- **Python** (tested on Python 3.14 on Linux)
- **[OpenCV (`opencv-python`)](https://opencv.org/)** — webcam capture and real-time vector HUD rendering
- **[MediaPipe Tasks (`mediapipe`)](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer)** — `LIVE_STREAM` 21-point hand landmark tracking and gesture recognition
- **[pygame-ce](https://pyga.me/)** — low-latency polyphonic audio playback and looping sustain channels
- **[NumPy](https://numpy.org/)** — procedural audio synthesis and crossfading
- **[Hugging Face Hub (`huggingface_hub`)](https://huggingface.co/litert-community/MediaPipe-GestureRecognizer)** — automatic model download

---

## Project Structure

```text
Computer_Vision_Controlled_Synth/
├── two_hand_chords.py         # Main two-hand chord & sustain synthesizer
├── gesture_sound.py           # Single-hand 7-gesture soundboard
├── sounds/                    # Auto-generated WAV sounds for gesture_sound.py
├── gesture_recognizer.task    # Optional local MediaPipe model (downloaded if absent)
├── .gitignore
└── README.md
```

*(Keep whichever script you use; `sounds/` and `gesture_recognizer.task` are created or downloaded automatically at runtime.)*

---

## Installation

1. **Clone the repository**
   ```bash
   git clone [https://github.com/RisingPhoenix07/Computer_Vision_Controlled_Synth.git](https://github.com/RisingPhoenix07/Computer_Vision_Controlled_Synth.git)
   cd Computer_Vision_Controlled_Synth
   ```

2. **Create and activate a virtual environment** (recommended on Linux / PEP 668 systems)
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
   *(If `venv` fails on Debian/Ubuntu, run `sudo apt install python3-venv` first.)*

3. **Install dependencies**
   ```bash
   python -m pip install --upgrade pip
   python -m pip install mediapipe huggingface_hub pygame-ce opencv-python numpy
   ```

4. *(Optional)* **Pre-download the MediaPipe model locally**
   Both scripts download `gesture_recognizer.task` automatically on first run. If you'd prefer to fetch it directly (often faster and avoids Hugging Face warnings):
   ```bash
   curl -L -o gesture_recognizer.task \
     "[https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)"
   ```

---

## Usage

Make sure your virtual environment is active (`(venv)` shown in your prompt), then run:

### Two-Hand Chord Synth (Main Mode)
```bash
python two_hand_chords.py
```

### Single-Hand Gesture Soundboard
```bash
python gesture_sound.py
```

---

## Gesture Controls (`two_hand_chords.py`)

### Left Hand — Chords

| Chord | Extended Fingers | Pattern `(T, I, M, R, P)` |
| :---: | :--- | :---: |
| **C** | Thumb | `T` |
| **D** | Index | `I` |
| **E** | Thumb + Middle | `T+M` |
| **F** | Thumb + Index + Middle | `T+I+M` |
| **G** | Thumb + Middle + Ring | `T+M+R` |
| **A** | Thumb + Middle + Pinky | `T+M+P` |
| **B** | Thumb + Pinky | `T+P` |

- **Raise left hand above the `UP: SUSTAIN` line:** Prolongs the active chord (`HOLD` / `+ SUST`) using a seamless looping sustain layer until you lower your hand, drop the chord, or pause.

### Right Hand — Modifiers

| Action | Effect |
| :--- | :--- |
| **Hand height (Top / Mid / Bottom)** | Switch between **Octave 5**, **Octave 4**, and **Octave 3** |
| **Closed fist** | Switch active chord to **minor** (`Cm`–`Bm`); relax to return to major |

### Both Hands — Transport

| Gesture | Effect |
| :--- | :--- |
| **Both open palms** | Pause playback and fade out audio |
| **Both thumbs up** | Resume playback |

### Keyboard Shortcuts

| Key | Action | Script |
| :---: | :--- | :--- |
| `g` | Show / hide bottom chord reference dock | `two_hand_chords.py` |
| `s` | Swap chord hand and control hand (auto-mirrors icons & guides) | `two_hand_chords.py` |
| `m` | Mute / unmute audio | Both |
| `q` | Quit | Both |

---

## Single-Hand Sound Map (`gesture_sound.py`)

| Gesture | Default File | Synth Sound |
| :--- | :--- | :--- |
| `Closed_Fist` | `sounds/closed_fist.wav` | Punchy bass kick |
| `Open_Palm` | `sounds/open_palm.wav` | C major pad chord |
| `Pointing_Up` | `sounds/pointing_up.wav` | Crisp high ping |
| `Victory` | `sounds/victory.wav` | Two-note chime |
| `Thumb_Up` | `sounds/thumb_up.wav` | Rising triad arpeggio |
| `Thumb_Down` | `sounds/thumb_down.wav` | Descending glide |
| `ILoveYou` | `sounds/i_love_you.wav` | Warm Fmaj7 chord |

To swap in custom audio clips, place a matching `.mp3` or `.ogg` file (e.g., `sounds/closed_fist.mp3`) or replace the `.wav` file inside `sounds/`.

---

## Customization

Key constants at the top of `two_hand_chords.py` let you tune tracking and feel:

- `CAMERA_INDEX = 0` — change to `1` or `2` if using an external webcam
- `CHORD_HAND = "Left"` / `CONTROL_HAND = "Right"` — default hand roles
- `SUSTAIN_Y = 0.42` — vertical threshold for left-hand sustain (smaller = higher on screen)
- `SUSTAIN_RELEASE_MS = 500` — fade-out length when lowering your hand from sustain
- `OCT_HIGH_Y = 0.36` / `OCT_LOW_Y = 0.66` — right-hand octave zone boundaries
- `MIRROR_VIEW = True` — toggle mirrored webcam display

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'cv2'`** — You're running outside the environment where packages were installed (e.g., an empty `.venv` instead of `venv`, or VS Code Code Runner using bare `python3`). Activate the right environment with `source venv/bin/activate` and run `python two_hand_chords.py`, or in VS Code select the matching interpreter via **Ctrl+Shift+P → Python: Select Interpreter**.
- **`error: externally-managed-environment` (PEP 668)** — Always install packages inside an activated `venv` rather than system Python.
- **Slow model download from Hugging Face** — Try `HF_HUB_DISABLE_XET=1 python two_hand_chords.py`, or download `gesture_recognizer.task` directly with the `curl` command in the Installation section above. The `HF_TOKEN` warning is harmless.
- **Webcam won't open** — On Linux, check available devices with `ls /dev/video*` and update `CAMERA_INDEX`.
- **Crackling audio** — Increase the audio buffer size in `pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)` from `512` to `1024`.

---

## Contributing

Issues, ideas (custom 7th chords, strum/re-trigger gestures, MIDI output), and pull requests are welcome.