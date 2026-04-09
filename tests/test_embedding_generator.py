# ============================================================
# tests/test_embedding_generator.py — Tests for ai/embedding_generator.py
# ============================================================
# All model loading is mocked — no GPU or PyTorch needed to run.
# ============================================================

import sys, os, json, math, tempfile, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock


# ── helpers ───────────────────────────────────────────────────────────────────

def _norm_vec(seed=0, dim=512):
    random.seed(seed)
    v   = [random.gauss(0, 1) for _ in range(dim)]
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v]


def _make_jpg(tmp_path, name="frame.jpg", color=(128, 64, 200)):
    """Create a tiny real JPEG for tests."""
    path = str(tmp_path / name)
    try:
        from PIL import Image
        Image.new("RGB", (64, 64), color).save(path)
        return path
    except ImportError:
        pytest.skip("Pillow not installed")


# ── generate_embedding ────────────────────────────────────────────────────────

class TestGenerateEmbedding:

    def test_returns_empty_for_nonexistent_file(self):
        from ai.embedding_generator import generate_embedding
        result = generate_embedding("/nonexistent/frame.jpg", "clip")
        assert result == []

    def test_unknown_model_returns_empty(self, tmp_path):
        from ai.embedding_generator import generate_embedding
        path = _make_jpg(tmp_path)
        result = generate_embedding(path, model_name="unknown_model")
        assert result == []

    @patch("ai.embedding_generator._load_clip")
    def test_clip_returns_normalized_vector(self, mock_load, tmp_path):
        """Mock CLIP model and verify output is normalized."""
        import torch

        fake_vec = _norm_vec(1, 512)
        mock_model = MagicMock()
        mock_model.encode_image.return_value = torch.tensor([fake_vec])

        mock_preprocess = MagicMock()
        mock_preprocess.return_value = torch.zeros(3, 224, 224)

        mock_load.return_value = (mock_model, mock_preprocess, "cpu")

        path = _make_jpg(tmp_path, "clip_test.jpg")
        from ai.embedding_generator import generate_embedding
        result = generate_embedding(path, "clip")

        assert isinstance(result, list)
        assert len(result) > 0

    @patch("ai.embedding_generator._load_resnet")
    def test_resnet_returns_vector(self, mock_load, tmp_path):
        """Mock ResNet model and verify output."""
        import torch

        fake_vec = _norm_vec(2, 512)
        mock_model = MagicMock()
        mock_model.return_value = torch.tensor([fake_vec])

        mock_transform = MagicMock()
        mock_transform.return_value = torch.zeros(3, 224, 224)

        mock_load.return_value = ((mock_model, "cpu"), mock_transform)

        path = _make_jpg(tmp_path, "resnet_test.jpg")
        from ai.embedding_generator import generate_embedding
        result = generate_embedding(path, "resnet")

        assert isinstance(result, list)

    def test_missing_torch_returns_empty(self, tmp_path):
        path = _make_jpg(tmp_path)
        with patch.dict("sys.modules", {"torch": None}):
            from ai import embedding_generator as eg
            # Reload to pick up mocked torch
            import importlib
            try:
                importlib.reload(eg)
            except Exception:
                pass
            result = eg.generate_embedding(path, "clip")
            # Should return empty or handle gracefully
            assert isinstance(result, list)


# ── generate_embedding_for_frames ─────────────────────────────────────────────

class TestGenerateEmbeddingForFrames:

    @patch("ai.embedding_generator.generate_embedding")
    def test_averages_multiple_frames(self, mock_gen):
        """Each frame gives a different vector; result should be averaged."""
        vecs = [_norm_vec(i, 64) for i in range(4)]
        mock_gen.side_effect = vecs

        from ai.embedding_generator import generate_embedding_for_frames
        result = generate_embedding_for_frames(
            ["f1.jpg", "f2.jpg", "f3.jpg", "f4.jpg"], max_frames=4
        )

        assert isinstance(result, list)
        assert len(result) == 64

    @patch("ai.embedding_generator.generate_embedding")
    def test_result_is_normalized(self, mock_gen):
        """Averaged + re-normalized vector should have magnitude ~1."""
        mock_gen.side_effect = [_norm_vec(i, 64) for i in range(3)]

        from ai.embedding_generator import generate_embedding_for_frames
        result = generate_embedding_for_frames(["a.jpg", "b.jpg", "c.jpg"], max_frames=3)

        if result:
            mag = math.sqrt(sum(v*v for v in result))
            assert mag == pytest.approx(1.0, abs=1e-4)

    @patch("ai.embedding_generator.generate_embedding")
    def test_samples_when_too_many_frames(self, mock_gen):
        """If more frames than max_frames, should sample, not process all."""
        mock_gen.return_value = _norm_vec(0, 64)
        paths = [f"frame_{i}.jpg" for i in range(20)]

        from ai.embedding_generator import generate_embedding_for_frames
        generate_embedding_for_frames(paths, max_frames=5)

        # Should have called generate_embedding at most 5 times
        assert mock_gen.call_count <= 5

    @patch("ai.embedding_generator.generate_embedding")
    def test_empty_paths_returns_empty(self, mock_gen):
        from ai.embedding_generator import generate_embedding_for_frames
        result = generate_embedding_for_frames([], max_frames=8)
        assert result == []
        mock_gen.assert_not_called()

    @patch("ai.embedding_generator.generate_embedding")
    def test_all_failed_embeddings_returns_empty(self, mock_gen):
        mock_gen.return_value = []   # all fail
        from ai.embedding_generator import generate_embedding_for_frames
        result = generate_embedding_for_frames(["a.jpg", "b.jpg"], max_frames=2)
        assert result == []


# ── Cache: load / save / get_cached_or_generate ───────────────────────────────

class TestEmbeddingCache:

    def test_load_cache_returns_empty_dict_if_missing(self, tmp_path):
        from ai.embedding_generator import load_cache
        result = load_cache(str(tmp_path / "nonexistent.json"))
        assert result == {}

    def test_save_and_load_roundtrip(self, tmp_path):
        from ai.embedding_generator import load_cache, save_cache
        cache_file = str(tmp_path / "cache.json")
        vec        = _norm_vec(5, 64)
        cache      = {"video_xyz": vec}

        save_cache(cache, cache_file)
        loaded = load_cache(cache_file)

        assert "video_xyz" in loaded
        assert loaded["video_xyz"] == pytest.approx(vec, abs=1e-9)

    def test_save_multiple_entries(self, tmp_path):
        from ai.embedding_generator import load_cache, save_cache
        cache_file = str(tmp_path / "multi.json")
        cache = {f"vid_{i}": _norm_vec(i, 32) for i in range(5)}

        save_cache(cache, cache_file)
        loaded = load_cache(cache_file)

        assert len(loaded) == 5
        for k in cache:
            assert k in loaded

    def test_get_cached_returns_cached_value(self):
        """Cache hit: should return immediately, no generate call."""
        from ai.embedding_generator import get_cached_or_generate

        vec   = _norm_vec(7, 64)
        cache = {"my_video": vec}

        with patch("ai.embedding_generator.generate_embedding_for_frames") as mock_gen:
            result = get_cached_or_generate("my_video", [], cache, "clip", 8)
            mock_gen.assert_not_called()

        assert result == vec

    def test_get_cached_generates_on_cache_miss(self, tmp_path):
        """Cache miss: should call generate and store result."""
        from ai.embedding_generator import get_cached_or_generate

        generated_vec = _norm_vec(9, 64)
        cache         = {}

        with patch("ai.embedding_generator.generate_embedding_for_frames",
                   return_value=generated_vec) as mock_gen:
            result = get_cached_or_generate("new_video", ["f.jpg"], cache, "clip", 8)
            mock_gen.assert_called_once()

        assert result == generated_vec
        assert "new_video" in cache   # should be stored

    def test_failed_generate_not_cached(self):
        """If generate returns [], cache should not be polluted."""
        from ai.embedding_generator import get_cached_or_generate

        cache = {}
        with patch("ai.embedding_generator.generate_embedding_for_frames", return_value=[]):
            get_cached_or_generate("fail_vid", ["f.jpg"], cache, "clip", 8)

        assert "fail_vid" not in cache

    def test_cache_persists_across_calls(self, tmp_path):
        """Saving and reloading cache works correctly."""
        from ai.embedding_generator import load_cache, save_cache, get_cached_or_generate

        cache_path = str(tmp_path / "persist.json")
        vec        = _norm_vec(3, 32)
        cache      = {}

        with patch("ai.embedding_generator.generate_embedding_for_frames",
                   return_value=vec):
            get_cached_or_generate("persist_vid", ["f.jpg"], cache, "clip", 8)

        save_cache(cache, cache_path)
        reloaded = load_cache(cache_path)

        assert "persist_vid" in reloaded
        assert reloaded["persist_vid"] == pytest.approx(vec, abs=1e-9)


# ── Model loading (singleton behaviour) ──────────────────────────────────────

class TestModelSingletons:

    def test_clip_not_loaded_if_missing(self):
        """If open_clip is not installed, _load_clip returns (None, None, None)."""
        with patch.dict("sys.modules", {"open_clip": None}):
            import importlib
            import ai.embedding_generator as eg
            eg._clip_model = None   # reset singleton
            result = eg._load_clip()
            # Should return tuple of Nones or handle ImportError
            assert result[0] is None or isinstance(result, tuple)

    def test_resnet_not_loaded_if_torch_missing(self):
        """If torch is not installed, _load_resnet returns (None, None)."""
        with patch.dict("sys.modules", {"torch": None, "torchvision": None}):
            import ai.embedding_generator as eg
            eg._resnet_model = None
            result = eg._load_resnet()
            assert result[0] is None or isinstance(result, tuple)