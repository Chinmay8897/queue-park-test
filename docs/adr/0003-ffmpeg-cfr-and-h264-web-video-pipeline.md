# ADR-0003: Enforce Two-Pass FFmpeg CFR Normalization and H.264 yuv420p Web Transcoding

## Status
Accepted

## Date
2026-11-18

## Context
Users will upload videos from smartphones, IP cameras, and public datasets in diverse containers (`.avi`, `.mov`, `.mkv`, `.webm`, `.mp4`). Many CCTV and phone cameras record at Variable Frame Rates (VFR), while `DwellEngine` computes elapsed time strictly from frame indices ($t = \text{frame\_idx} / \text{fps}$)[cite: 1, 2]. Additionally, OpenCV's `cv2.VideoWriter_fourcc(*"mp4v")` outputs MPEG-4 Part 2 streams that modern web browsers refuse to play inside HTML5 `<video>` tags[cite: 1, 2].

## Decision
Every uploaded video job will execute a mandatory two-pass FFmpeg pipeline:
1. **Pre-Inference CFR Pass**: Transcode `raw_input.<ext>` to constant `25 fps` (or `24 fps` for fixed-bay parking) via `ffmpeg -y -i raw_input -vf fps=25 -c:v libx264 -crf 23 -an input_cfr.mp4`[cite: 1, 2].
2. **Post-Inference Web Pass**: Transcode OpenCV's annotated `demo_raw.mp4` to browser-compatible H.264 via `ffmpeg -y -i demo_raw.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart demo_web.mp4`[cite: 1, 2].

## Consequences
### Positive
- Guarantees 100% browser playback and instant timeline scrubbing across Chrome, Edge, Firefox, and Safari.
- Eliminates frame-rate drift on VFR CCTV footage[cite: 1, 2].
### Negative
- Adds ~1–2 seconds of FFmpeg transcoding overhead per uploaded video job.