"""Video normalization and metadata extraction service."""
import subprocess
from pathlib import Path

import cv2

from app.errors import VideoNormalizationError


def extract_frame0_and_meta(video_path: Path, frame0_output_path: Path) -> dict:
    """Extract frame_0.jpg and video metadata using OpenCV."""
    if not video_path.is_file():
        raise VideoNormalizationError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoNormalizationError(f"Could not open video file: {video_path}")

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise VideoNormalizationError("Failed to read frame 0 from video file")

    frame0_output_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(frame0_output_path), frame)
    if not success:
        cap.release()
        raise VideoNormalizationError(f"Failed to write frame 0 to {frame0_output_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = (frame_count / native_fps) if native_fps > 0 else 0.0

    cap.release()

    return {
        "width": width,
        "height": height,
        "native_fps": round(native_fps, 2),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
    }


def normalize_to_cfr(
    raw_video_path: Path, output_cfr_path: Path, target_fps: int = 25
) -> Path:
    """Convert arbitrary uploaded video container to Constant Frame Rate (CFR) MP4."""
    if not raw_video_path.is_file():
        raise VideoNormalizationError(f"Raw video not found: {raw_video_path}")

    output_cfr_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_video_path),
        "-vf",
        f"fps={target_fps}",
        "-c:v",
        "libx264",
        "-crf",
        "23",
        "-an",
        str(output_cfr_path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        if proc.returncode != 0:
            raise VideoNormalizationError(
                f"FFmpeg CFR normalization failed (code {proc.returncode}): {proc.stderr}"
            )
    except FileNotFoundError:
        raise VideoNormalizationError(
            "ffmpeg executable not found in system PATH"
        ) from None

    if not output_cfr_path.is_file():
        raise VideoNormalizationError(
            f"Normalized CFR video was not created at {output_cfr_path}"
        )

    return output_cfr_path


def transcode_to_web(demo_raw_path: Path, demo_web_path: Path) -> Path:
    """Transcode annotated raw video to browser-compatible H.264 yuv420p (+faststart)."""
    if not demo_raw_path.is_file():
        raise VideoNormalizationError(f"Raw annotated video not found: {demo_raw_path}")

    demo_web_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(demo_raw_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(demo_web_path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        if proc.returncode != 0:
            raise VideoNormalizationError(
                f"FFmpeg web transcoding failed (code {proc.returncode}): {proc.stderr}"
            )
    except FileNotFoundError:
        raise VideoNormalizationError(
            "ffmpeg executable not found in system PATH"
        ) from None

    if not demo_web_path.is_file():
        raise VideoNormalizationError(
            f"Transcoded web video was not created at {demo_web_path}"
        )

    return demo_web_path

