# ============================================================
# processing/media_handler.py — Download media & extract frames
# ============================================================

import os
import logging
import requests
import random

logger = logging.getLogger(__name__)


def generate_sparse_timestamps(duration: float, num_samples: int = 3) -> list:
    """
    Bug 2 FIX: Randomized distributed sampling to avoid predictability.
    Divides duration into segments to prevent clustering.
    """
    timestamps = []
    start = 0.1 * duration
    end = 0.9 * duration
    segment = (end - start) / max(num_samples, 1)
    for i in range(num_samples):
        sec = random.uniform(start + i * segment, start + (i + 1) * segment)
        timestamps.append(sec)
    return timestamps


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ── Input video: extract multiple keyframes ────────────────────────

def extract_keyframes(video_path: str,
                      out_dir: str = "input_frames",
                      n: int = 4) -> list:
    """
    Extract multiple keyframes from predetermined timestamps to provide
    robust pHash matching against candidate thumbnails.
    Timestamps (approx): 0s, 10s, 30s, 60s.
    """
    try:
        import cv2
    except ImportError:
        logger.error("❌ OpenCV not installed")
        return []

    ensure_dir(out_dir)
    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total_frames == 0:
        logger.error(f"❌ Cannot read video: {video_path}")
        cap.release()
        return []

    # Safe positions for 0s, 10s, 30s, 60s
    target_seconds = [0.0, 10.0, 30.0, 60.0][:n]
    positions = [min(int(fps * sec), total_frames - 1) for sec in target_seconds]
    # Deduplicate positions just in case the video is very short
    positions = sorted(list(set(positions)))
    
    saved = []
    for i, pos in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret:
            ts   = pos / fps
            path = os.path.join(out_dir, f"keyframe_{i}_{ts:.1f}s.jpg")
            cv2.imwrite(path, frame)
            saved.append(path)
            logger.info(f"  📸 Source keyframe saved: {path}")

    cap.release()
    return saved


# ── Thumbnail download ────────────────────────────────────────────────────────

def download_thumbnail(url: str, media_id: str,
                       out_dir: str = "thumbnails") -> str | None:
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, f"{media_id}.jpg")

    if os.path.exists(out_path):
        return out_path

    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(r.content)
        return out_path
    except Exception as e:
        logger.error(f"  ❌ Thumbnail failed ({media_id}): {e}")
        return None


# ── Video preview download ────────────────────────────────────────────────────

def download_video_preview(video_url: str, media_id: str,
                            out_dir: str = "media",
                            max_seconds: int = 30) -> str | None:
    """Download first max_seconds of video using yt-dlp."""
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, f"{media_id}.mp4")

    if os.path.exists(out_path):
        return out_path

    try:
        import yt_dlp
        ydl_opts = {
            "outtmpl":            out_path,
            "format":             "worst[ext=mp4]/worst",
            "quiet":              True,
            "no_warnings":        True,
            "postprocessor_args": ["-t", str(max_seconds)],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
        return out_path if os.path.exists(out_path) else None
    except ImportError:
        logger.error("  ❌ yt-dlp not installed")
        return None
    except Exception as e:
        logger.error(f"  ❌ Video download failed ({media_id}): {e}")
        return None


# ── Frame extraction ──────────────────────────────────────────────────────────

def extract_frames(video_path: str, media_id: str,
                   out_dir: str = "media",
                   interval_seconds: float = 2,
                   max_frames: int = 8,
                   sparse_timestamps: list = None) -> list:
    """
    Extract frames. If sparse_timestamps is given, specifically extract those seconds.
    """
    try:
        import cv2
    except ImportError:
        logger.error("  ❌ OpenCV not installed.")
        return []

    frames_dir = os.path.join(out_dir, f"{media_id}_frames")
    ensure_dir(frames_dir)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    saved = []

    if sparse_timestamps:
        # Sparse/Fallback extraction: seek directly to target timestamps
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for sec in sparse_timestamps:
            pos = min(int(fps * sec), total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if ret:
                path = os.path.join(frames_dir, f"frame_sparse_{sec}s.jpg")
                cv2.imwrite(path, frame)
                saved.append(path)
    else:
        # Dense extraction
        frame_interval = max(1, int(fps * interval_seconds))
        count = 0
        while len(saved) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if count % frame_interval == 0:
                path = os.path.join(frames_dir, f"frame_{len(saved):04d}_{count/fps:.1f}s.jpg")
                cv2.imwrite(path, frame)
                saved.append(path)
            count += 1

    cap.release()
    return saved


# ── Smart processor ────────────────────────────────────────────

def get_frames_for_candidate(candidate: dict,
                              media_dir: str = "media",
                              thumb_dir: str = "thumbnails",
                              interval: float = 2,
                              max_frames: int = 8,
                              fallback_sampling: bool = False,
                              skip_video: bool = False) -> tuple:
    media_id      = candidate.get("media_id", "unknown")
    video_url     = candidate.get("video_url")
    thumbnail_url = candidate.get("thumbnail_url")

    thumb_path = None
    if thumbnail_url:
        thumb_path = download_thumbnail(thumbnail_url, media_id, thumb_dir)

    if skip_video or not video_url:
        return [thumb_path] if thumb_path else [], thumb_path

    # Video extraction
    local_video = download_video_preview(video_url, media_id, media_dir, max_seconds=30)
    if local_video:
        if fallback_sampling:
            # Bug 2 FIX: Randomized sampling distributed across the 30s preview
            sparse_timestamps = generate_sparse_timestamps(30.0, num_samples=3)
            frames = extract_frames(local_video, media_id, media_dir, sparse_timestamps=sparse_timestamps)
        else:
            # Stage 3
            frames = extract_frames(local_video, media_id, media_dir, interval, max_frames)
        
        if frames:
            return frames, thumb_path

    return [thumb_path] if thumb_path else [], thumb_path