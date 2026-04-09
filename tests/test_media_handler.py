# ============================================================
# tests/test_media_handler.py — Tests for processing/media_handler.py
# ============================================================

import sys, os, tempfile, shutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock


# ── helpers ───────────────────────────────────────────────────────────────────

def make_test_image(path, color=(100, 150, 200), size=(64, 64)):
    """Create a small JPEG for tests that need a real image."""
    try:
        from PIL import Image
        img = Image.new("RGB", size, color)
        img.save(path)
    except ImportError:
        return False


def make_test_video(path, duration_frames=50, fps=25):
    """Create a tiny black mp4 for tests that need a real video."""
    try:
        import cv2
        import numpy as np
        h, w   = 64, 64
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out    = cv2.VideoWriter(path, fourcc, fps, (w, h))
        frame  = np.zeros((h, w, 3), dtype=np.uint8)
        for _ in range(duration_frames):
            out.write(frame)
        out.release()
        return True
    except ImportError:
        return False


# ── download_thumbnail ────────────────────────────────────────────────────────

class TestDownloadThumbnail:

    def test_saves_file_on_success(self, tmp_path):
        from processing.media_handler import download_thumbnail

        fake_img = b"\xff\xd8\xff" + b"\x00" * 100   # fake JPEG bytes

        with patch("processing.media_handler.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.content = fake_img
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            result = download_thumbnail(
                "https://example.com/thumb.jpg",
                "test_video_01",
                out_dir=str(tmp_path),
            )

        assert result is not None
        assert os.path.exists(result)

    def test_returns_none_on_http_error(self, tmp_path):
        from processing.media_handler import download_thumbnail

        with patch("processing.media_handler.requests.get") as mock_get:
            mock_get.side_effect = Exception("Network error")
            result = download_thumbnail("http://bad.url/x.jpg", "fail_id", str(tmp_path))

        assert result is None

    def test_skips_download_if_already_exists(self, tmp_path):
        from processing.media_handler import download_thumbnail

        existing = tmp_path / "cached_id.jpg"
        existing.write_bytes(b"fake")

        with patch("processing.media_handler.requests.get") as mock_get:
            result = download_thumbnail("http://url/x.jpg", "cached_id", str(tmp_path))
            mock_get.assert_not_called()

        assert result == str(existing)


# ── extract_keyframes ─────────────────────────────────────────────────────────

class TestExtractKeyframes:

    def test_extracts_correct_number_of_keyframes(self, tmp_path):
        from processing.media_handler import extract_keyframes

        video_path = str(tmp_path / "test.mp4")
        if not make_test_video(video_path, duration_frames=75, fps=25):
            pytest.skip("OpenCV not installed")

        frames = extract_keyframes(video_path, out_dir=str(tmp_path), n=3)
        assert len(frames) == 3

    def test_keyframes_are_jpeg_files(self, tmp_path):
        from processing.media_handler import extract_keyframes

        video_path = str(tmp_path / "test.mp4")
        if not make_test_video(video_path):
            pytest.skip("OpenCV not installed")

        frames = extract_keyframes(video_path, out_dir=str(tmp_path), n=2)
        for f in frames:
            assert f.endswith(".jpg")
            assert os.path.exists(f)

    def test_invalid_video_returns_empty(self, tmp_path):
        from processing.media_handler import extract_keyframes

        bad_path = str(tmp_path / "not_a_video.mp4")
        with open(bad_path, "w") as f:
            f.write("garbage")

        frames = extract_keyframes(bad_path, out_dir=str(tmp_path))
        assert frames == []

    def test_nonexistent_file_returns_empty(self, tmp_path):
        from processing.media_handler import extract_keyframes

        frames = extract_keyframes("/nonexistent/video.mp4", out_dir=str(tmp_path))
        assert frames == []


# ── extract_frames ────────────────────────────────────────────────────────────

class TestExtractFrames:

    def test_extracts_up_to_max_frames(self, tmp_path):
        from processing.media_handler import extract_frames

        video_path = str(tmp_path / "test.mp4")
        if not make_test_video(video_path, duration_frames=100, fps=25):
            pytest.skip("OpenCV not installed")

        frames = extract_frames(video_path, "vid1", str(tmp_path),
                                interval_seconds=1, max_frames=4)
        assert len(frames) <= 4
        assert len(frames) >= 1

    def test_returns_existing_jpg_paths(self, tmp_path):
        from processing.media_handler import extract_frames

        video_path = str(tmp_path / "test.mp4")
        if not make_test_video(video_path, duration_frames=50, fps=25):
            pytest.skip("OpenCV not installed")

        frames = extract_frames(video_path, "vid2", str(tmp_path))
        for f in frames:
            assert f.endswith(".jpg")
            assert os.path.exists(f)

    def test_invalid_video_returns_empty(self, tmp_path):
        from processing.media_handler import extract_frames

        bad = str(tmp_path / "garbage.mp4")
        with open(bad, "w") as f:
            f.write("not a video")

        frames = extract_frames(bad, "bad", str(tmp_path))
        assert frames == []


# ── get_frames_for_candidate ──────────────────────────────────────────────────

class TestGetFramesForCandidate:

    def test_thumbnail_only_when_skip_video(self, tmp_path):
        from processing.media_handler import get_frames_for_candidate

        fake_bytes = b"\xff\xd8\xff" + b"\x00" * 50

        with patch("processing.media_handler.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.content = fake_bytes
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            frames, thumb = get_frames_for_candidate(
                {"media_id": "t1",
"video_url": "https://yt.com/watch?v=t1",
"thumbnail_url": "https://img.yt.com/t1.jpg"},
                media_dir=str(tmp_path),
                thumb_dir=str(tmp_path),
                skip_video=True,
            )

        assert thumb is not None
        assert len(frames) == 1
        assert frames[0] == thumb

    def test_no_media_returns_empty_tuple(self, tmp_path):
        from processing.media_handler import get_frames_for_candidate

        frames, thumb = get_frames_for_candidate(
            {"media_id": "empty", "video_url": None, "thumbnail_url": None},
            media_dir=str(tmp_path),
            thumb_dir=str(tmp_path),
        )
        assert frames == []
        assert thumb is None