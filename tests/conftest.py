# ============================================================
# tests/conftest.py — Shared pytest fixtures
# ============================================================

import sys, os, math, random, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


@pytest.fixture
def random_embedding():
    """Normalized 512-d random embedding (matches CLIP output dim)."""
    def _make(seed=42, dim=512):
        random.seed(seed)
        v   = [random.gauss(0, 1) for _ in range(dim)]
        mag = math.sqrt(sum(x*x for x in v))
        return [x/mag for x in v]
    return _make


@pytest.fixture
def small_embedding():
    """Normalized 64-d embedding for fast tests."""
    def _make(seed=0):
        random.seed(seed)
        v   = [random.gauss(0, 1) for _ in range(64)]
        mag = math.sqrt(sum(x*x for x in v))
        return [x/mag for x in v]
    return _make


@pytest.fixture
def mock_candidate(small_embedding):
    """Factory for a candidate dict with a real embedding."""
    def _make(video_id="test_vid", seed=99, platform="YouTube"):
        return {
            "platform":      platform,
            "media_id":      video_id,
            "video_url":     f"https://youtube.com/watch?v={video_id}",
            "thumbnail_url": f"https://img.yt.com/{video_id}.jpg",
            "title":         f"Video {video_id}",
            "channel_name":  "TestChan",
            "publish_date":  "2024-01-01T00:00:00Z",
            "embedding":     small_embedding(seed),
        }
    return _make


@pytest.fixture
def tmp_image(tmp_path):
    """A real small JPEG image on disk."""
    path = str(tmp_path / "test_frame.jpg")
    try:
        from PIL import Image
        Image.new("RGB", (64, 64), (128, 64, 200)).save(path)
        return path
    except ImportError:
        pytest.skip("Pillow not installed")


@pytest.fixture
def tmp_video(tmp_path):
    """A real tiny mp4 on disk."""
    path = str(tmp_path / "test_video.mp4")
    try:
        import cv2, numpy as np
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out    = cv2.VideoWriter(path, fourcc, 25, (64, 64))
        frame  = np.zeros((64, 64, 3), dtype=np.uint8)
        for _ in range(50):
            out.write(frame)
        out.release()
        return path
    except ImportError:
        pytest.skip("OpenCV / numpy not installed")