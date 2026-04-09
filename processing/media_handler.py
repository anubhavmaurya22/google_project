# ============================================================
# processing/media_handler.py — Download media & extract frames
# ============================================================
# Changes from v1:
#   • extract_keyframes() — 3 strategic keyframes from input video
#   • get_frames_for_candidate() — thumbnail-first (no video download
#     unless thumbnail CLIP score passes the gate)
#   • thumbnail_path returned alongside frames so Stage-1/2 can use it
# ============================================================

import os
import logging
import requests

logger = logging.getLogger(__name__)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ── Input video: extract 3 keyframes (not all frames) ────────────────────────

def extract_keyframes(video_path: str,
                      out_dir: str = "input_frames",
                      n: int = 3) -> list:
    """
    Extract n keyframes from strategic positions in the video:
    10%, 50%, 90% of total duration.

    This gives a representative fingerprint of the whole video
    using only 3 images instead of potentially 50+.

    Returns:
        List of saved frame paths.
    """
    try:
        import cv2
    except ImportError:
        logger.error("❌ OpenCV not installed. Run: pip install opencv-python")
        return []

    ensure_dir(out_dir)
    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total_frames == 0:
        logger.error(f"❌ Cannot read video: {video_path}")
        cap.release()
        return []

    positions = [int(total_frames * p) for p in [0.10, 0.50, 0.90]][:n]
    saved     = []

    for i, pos in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret:
            ts   = pos / fps
            path = os.path.join(out_dir, f"keyframe_{i}_{ts:.1f}s.jpg")
            cv2.imwrite(path, frame)
            saved.append(path)
            logger.info(f"  📸 Keyframe {i+1}/{n} saved: {path}")

    cap.release()
    logger.info(f"✅ {len(saved)} keyframes extracted from input video")
    return saved


# ── Thumbnail download ────────────────────────────────────────────────────────

def download_thumbnail(url: str, media_id: str,
                       out_dir: str = "thumbnails") -> str | None:
    """Download a thumbnail. Returns local path or None."""
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, f"{media_id}.jpg")

    if os.path.exists(out_path):
        return out_path

    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        with open(out_path, "wb") as f:
            f.write(r.content)
        logger.info(f"  🖼️  Thumbnail: {out_path}")
        return out_path
    except Exception as e:
        logger.error(f"  ❌ Thumbnail failed ({media_id}): {e}")
        return None


# ── Video preview download ────────────────────────────────────────────────────

def download_video_preview(video_url: str, media_id: str,
                            out_dir: str = "media",
                            max_seconds: int = 30) -> str | None:
    """Download first max_seconds of video via yt-dlp. Returns path or None."""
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
        logger.info(f"  ⬇️  Downloading preview: {media_id} (max {max_seconds}s)")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
        return out_path if os.path.exists(out_path) else None
    except ImportError:
        logger.error("  ❌ yt-dlp not installed. Run: pip install yt-dlp")
        return None
    except Exception as e:
        logger.error(f"  ❌ Video download failed ({media_id}): {e}")
        return None


# ── Frame extraction ──────────────────────────────────────────────────────────

def extract_frames(video_path: str, media_id: str,
                   out_dir: str = "media",
                   interval_seconds: float = 2,
                   max_frames: int = 8) -> list:
    """Extract frames every interval_seconds, up to max_frames."""
    try:
        import cv2
    except ImportError:
        logger.error("  ❌ OpenCV not installed.")
        return []

    frames_dir = os.path.join(out_dir, f"{media_id}_frames")
    ensure_dir(frames_dir)

    cap            = cv2.VideoCapture(video_path)
    fps            = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(fps * interval_seconds))
    saved, count   = [], 0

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
    logger.info(f"  🎞️  {len(saved)} frames → {frames_dir}/")
    return saved


# ── Smart per-candidate processor ────────────────────────────────────────────

def get_frames_for_candidate(candidate: dict,
                              media_dir: str = "media",
                              thumb_dir: str = "thumbnails",
                              interval: float = 2,
                              max_frames: int = 8,
                              skip_video: bool = False) -> tuple:
    """
    Get frames for one candidate using thumbnail-first strategy.

    Flow:
      1. Always download thumbnail (free, needed for Stage-1/2 filters)
      2. If skip_video=True → return only thumbnail
      3. Otherwise → download video + extract frames

    Args:
        candidate:   dict with media_id, video_url, thumbnail_url
        skip_video:  True = thumbnail only (used when Stage-2 hasn't passed yet)

    Returns:
        (frame_paths: list, thumbnail_path: str | None)
    """
    media_id      = candidate.get("media_id", "unknown")
    video_url     = candidate.get("video_url")
    thumbnail_url = candidate.get("thumbnail_url")

    # Always get thumbnail (needed for pHash + Stage-2 CLIP)
    thumb_path = None
    if thumbnail_url:
        thumb_path = download_thumbnail(thumbnail_url, media_id, thumb_dir)

    if skip_video or not video_url:
        frames = [thumb_path] if thumb_path else []
        return frames, thumb_path

    # Full video download
    local_video = download_video_preview(video_url, media_id, media_dir)
    if local_video:
        frames = extract_frames(local_video, media_id, media_dir, interval, max_frames)
        if frames:
            return frames, thumb_path

    # Fallback to thumbnail only
    frames = [thumb_path] if thumb_path else []
    return frames, thumb_path