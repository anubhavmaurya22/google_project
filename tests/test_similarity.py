# ============================================================
# tests/test_similarity.py — Unit tests for ai/similarity.py
# ============================================================

import sys, os, math, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from ai.similarity import (
    cosine_similarity, classify_match,
    phash_similarity, compare_input_to_candidates,
)


class TestCosineSimilarity:

    def test_identical_vectors_return_1(self):
        v = [0.1, 0.5, 0.3, 0.8]
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors_return_0(self):
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0, abs=1e-5)

    def test_empty_vectors_return_0(self):
        assert cosine_similarity([], [1.0]) == 0.0
        assert cosine_similarity([1.0], []) == 0.0
        assert cosine_similarity([], [])    == 0.0

    def test_zero_vector_returns_0(self):
        assert cosine_similarity([0.0, 0.0], [1.0, 0.5]) == 0.0

    def test_different_lengths_padded(self):
        score = cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])
        assert score == pytest.approx(1.0, abs=1e-5)

    def test_score_between_0_and_1(self):
        import random
        random.seed(7)
        a = [random.random() for _ in range(128)]
        b = [random.random() for _ in range(128)]
        s = cosine_similarity(a, b)
        assert 0.0 <= s <= 1.0

    def test_known_orthogonal(self):
        assert cosine_similarity([1.0, 0.0, 0.0], [0.0, 1.0, 1.0]) == pytest.approx(0.0, abs=1e-5)


class TestClassifyMatch:

    def test_high_confidence(self):
        assert classify_match(0.95) == "High"
        assert classify_match(0.90) == "High"

    def test_medium_confidence(self):
        assert classify_match(0.85) == "Medium"
        assert classify_match(0.80) == "Medium"

    def test_below_threshold_none(self):
        assert classify_match(0.79) is None
        assert classify_match(0.00) is None

    def test_custom_thresholds(self):
        assert classify_match(0.75, threshold_high=0.80, threshold_medium=0.70) == "Medium"
        assert classify_match(0.95, threshold_high=0.80, threshold_medium=0.70) == "High"
        assert classify_match(0.65, threshold_high=0.80, threshold_medium=0.70) is None

    def test_exact_boundary_high(self):
        assert classify_match(0.90, 0.90, 0.80) == "High"

    def test_exact_boundary_medium(self):
        assert classify_match(0.80, 0.90, 0.80) == "Medium"

    def test_just_below_medium(self):
        assert classify_match(0.7999, 0.90, 0.80) is None


class TestPhashSimilarity:

    def _jpg(self, color):
        try:
            from PIL import Image
            img = Image.new("RGB", (64, 64), color)
            f   = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            img.save(f.name)
            return f.name
        except ImportError:
            pytest.skip("Pillow not installed")

    def test_same_image_score_is_1(self):
        p = self._jpg((200, 100, 50))
        assert phash_similarity(p, p) == pytest.approx(1.0, abs=0.05)

    def test_black_vs_white_score_low(self):
        p1 = self._jpg((0,   0,   0))
        p2 = self._jpg((255, 255, 255))
        assert phash_similarity(p1, p2) < 0.80

    def test_missing_file_passthrough(self):
        assert phash_similarity("/no/file.jpg", "/no/other.jpg") == 1.0

    def test_result_in_range(self):
        p1 = self._jpg((100, 150, 200))
        p2 = self._jpg((110, 140, 190))
        s  = phash_similarity(p1, p2)
        assert 0.0 <= s <= 1.0


class TestCompareInputToCandidates:

    def _vec(self, seed=0, dim=64):
        import random
        random.seed(seed)
        v   = [random.gauss(0, 1) for _ in range(dim)]
        mag = math.sqrt(sum(x*x for x in v))
        return [x/mag for x in v]

    def _cand(self, seed, title="Test", platform="YouTube"):
        return {
            "platform":   platform,
            "media_id":   f"id_{seed}",
            "video_url":  f"https://youtube.com/watch?v=id_{seed}",
            "title":      title,
            "embedding":  self._vec(seed),
            "publish_date": "2024-01-01",
            "channel_name": "Chan",
            "thumbnail_url": "",
        }

    def test_identical_embedding_high(self):
        inp   = self._vec(42)
        cands = [{**self._cand(0), "embedding": inp.copy()}]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)
        assert len(res) == 1
        assert res[0]["match_level"] == "High"
        assert res[0]["score"] == pytest.approx(1.0, abs=1e-4)

    def test_results_sorted_descending(self):
        inp   = self._vec(0)
        cands = [self._cand(s) for s in range(5)]
        cands[0]["embedding"] = [x * 0.9999 for x in inp]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)
        for i in range(len(res) - 1):
            assert res[i]["score"] >= res[i+1]["score"]

    def test_no_embedding_skipped(self):
        inp   = self._vec(5)
        cands = [{"platform":"YT","media_id":"x","video_url":"http://x",
                  "title":"No emb","thumbnail_url":"","publish_date":"","channel_name":""}]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)
        assert res == []

    def test_empty_candidates(self):
        assert compare_input_to_candidates(self._vec(9), [], 0.90, 0.80) == []

    def test_platform_preserved(self):
        inp   = self._vec(42)
        cands = [{**self._cand(0, platform="Instagram"), "embedding": inp.copy()}]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)
        if res:
            assert res[0]["platform"] == "Instagram"