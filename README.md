# HUSS Engine

A small native Rust app that watches you through your webcam and plays the **HUSS** sound every time you raise an arm. Raise it again and again for *HUSS HUSS HUSS*.

Inspired by the "In this town, everybody goes out partying except me... HUSS HUSS HUSS" trend.

- Real-time pose estimation with **MoveNet Lightning** (ONNX), no NVIDIA GPU needed
- Tracks **both arms** independently
- Mirrored preview, so it behaves like a mirror
- Big centered blackletter **Huss** in a new bright color each time, with an `x1`, `x2`, `x3` streak counter
- Overlapping sounds for fast repeats, with a short cooldown so raising both arms at once plays one HUSS

Built and tested on a MacBook Air (Apple Silicon).

## How it works

```
Webcam (OpenCV)
   |
   v
Resize to 192x192, BGR -> RGBA
   |
   v
MoveNet Lightning (ONNX Runtime via `ort`)
   |
   v
17 keypoints (y, x, score)
   |
   v
Per-arm state machine (shoulder vs. wrist)
   |
   +--> rodio plays assets/huss.wav
   +--> on-screen "Huss x{n}" overlay
```

**Gesture rule.** Each arm has a `Down`/`Up` state. A HUSS fires when the wrist rises above the shoulder by a small margin (`Down` to `Up`). The arm must drop back below the shoulder (`Up` to `Down`) before it can fire again. Holding your arm up gives one HUSS, not a stream.

**Model I/O.** The ONNX export used here takes `pixel_values` as `uint8 [1, 192, 192, 4]` (RGBA, NHWC) and returns `keypoints` as `float32 [1, 1, 17, 3]` holding `(y, x, score)` per keypoint, normalized 0 to 1.

**MoveNet keypoint indices used:** 5 left shoulder, 6 right shoulder, 9 left wrist, 10 right wrist.

## Requirements

- macOS (Apple Silicon recommended) with a webcam
- Rust 1.88 or newer
- OpenCV: `brew install opencv`
- A pose model, a sound clip and a font (see Setup)

## Setup

```bash
git clone <your-repo-url> huss-engine
cd huss-engine
mkdir -p models assets
```

**1. Pose model (MoveNet Lightning, Apache 2.0)**

```bash
curl -L -o models/movenet.onnx \
  https://huggingface.co/onnx-community/movenet-lightning-web/resolve/main/onnx/model.onnx
```

**2. Sound.** Put your clip at `assets/huss.wav`. For the best feel, use a short, clean HUSS:

- about 0.3 to 0.5 seconds
- the sound starts immediately, with no leading silence
- no music or voices in the clip
- a quick fade-out at the end
- WAV, 16-bit PCM, 44.1 kHz

If you need to cut it from a video (`brew install ffmpeg`):

```bash
ffmpeg -i original.mp4 -ss 0.00 -t 0.45 -vn -ar 44100 -c:a pcm_s16le \
  -af "afade=t=out:st=0.40:d=0.05,alimiter=limit=0.9" assets/huss.wav
```

**3. Font.** Download **UnifrakturCook** (SIL Open Font License) from Google Fonts as a **TTF** and save it as `assets/huss-font.ttf`. Any blackletter TTF works.

Your project should look like this:

```
huss-engine/
├── Cargo.toml
├── README.md
├── assets/
│   ├── huss.wav
│   └── huss-font.ttf
├── models/
│   └── movenet.onnx
└── src/
    └── main.rs
```

## Run

```bash
cargo run
```

Allow camera access for your terminal app when macOS asks. Stand back far enough that both shoulders and upper arms are in frame, then raise an arm. Press **q** in the video window to quit.

The first build is slow (OpenCV and ONNX Runtime). Avoid `cargo clean` so you keep the build cache.

## Dependencies

```toml
[dependencies]
opencv = { version = "0.102", features = ["clang-runtime"] }
ort = "=2.0.0-rc.15"
rodio = "=0.22.2"
ab_glyph = "0.2"
```

`ort` and `rodio` are pinned because their APIs change between releases.

## Tuning

Constants at the top of `src/main.rs`:

| Constant | Default | Effect |
|---|---|---|
| `RAISE_MARGIN` | `0.05` | How far above the shoulder the wrist must go (fraction of frame height). Raise it to cut false triggers, lower it if raises are missed. |
| `MIN_SCORE` | `0.3` | Minimum keypoint confidence to count a frame. |
| `SOUND_COOLDOWN` | `150 ms` | Minimum gap between sounds, so both arms together play one HUSS. |
| `STREAK_TIMEOUT` | `1500 ms` | Idle time before the `x` counter resets to `x1`. |
| `TEXT_DURATION` | `600 ms` | How long the "Huss" overlay stays on screen. |
| `PALETTE` | 8 colors | Bright colors (BGR) cycled per HUSS. |

## Troubleshooting

**OpenCV fails to compile (`dnn::Graph::append is ambiguous`).** The `opencv` crate is too old for your installed OpenCV 5. Use `opencv = "0.102"` or newer.

**`Could not read assets/huss.wav`.** The file is missing or misnamed. Run `ls -l assets/`. macOS hides file extensions, so check for `huss.wav.wav`. Run the app from the project root.

**`Could not read assets/huss-font.ttf` or "not a valid TTF/OTF font".** Download the TTF (not WOFF2) and save it under that exact name.

**`ort` compile errors.** The API differs between release candidates. This project targets `2.0.0-rc.15`, where you create an environment with `ort::init().build()?` and pass it to `Session::builder(&environment)`.

**Dots appear but the right arm is on the wrong side.** The preview is mirrored on purpose. The model runs on the un-flipped frame, so left and right stay anatomically correct.

**Triggers while typing or gesturing.** Increase `RAISE_MARGIN` (try `0.1`).

**Misses fast repeats.** Lower `RAISE_MARGIN` (try `0.02`), and make sure the wrist drops below the shoulder between raises.

## Roadmap

- Skeleton overlay lines between joints
- Per-user sensitivity setting
- A settings overlay or CLI flags instead of constants
- Splitting `main.rs` into `camera`, `pose`, `movement`, `audio` and `overlay` modules

## Credits and licenses

- **MoveNet** by Google, ONNX export by the Hugging Face ONNX Community (Apache 2.0)
- **UnifrakturCook** by j. 'mach' wust, based on work by Peter Wiegel (SIL OFL 1.1)
- Built with `opencv`, `ort`, `rodio` and `ab_glyph`
- The viral HUSS sound belongs to its original creator. This repo does not ship it. If you publish a demo, consider using your own recording or a royalty-free sound.

This project is for fun and learning.
