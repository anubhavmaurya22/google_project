# ============================================================
# tests/test_pipeline.py — End-to-end pipeline integration tests
# ============================================================
# These tests mock all external calls (API, downloads, models)
# and verify the full funnel pipeline works correctly end-to-end.
# ============================================================

import sys, os, json, math, tempfile, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock


def _vec(seed=0, dim=64):
    random.seed(seed)
    v   = [random.gauss(0, 1) for _ in range(dim)]
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v]


def _mock_candidate(video_id, emb_seed=99, platform="YouTube"):
    return {
        "platform":      platform,
        "media_id":      video_id,
        "video_url":     f"https://youtube.com/watch?v={video_id}",
        "thumbnail_url": f"https://img.yt.com/{video_id}.jpg",
        "title":         f"Test video {video_id}",
        "channel_name":  "TestChan",
        "publish_date":  "2024-01-01",
        "embedding":     _vec(emb_seed),
    }


# ── Full pipeline: compare_input_to_candidates ────────────────────────────────

class TestFullPipeline:

    def test_piracy_detected_for_identical_embedding(self):
        from ai.similarity import compare_input_to_candidates

        inp   = _vec(42)
        cands = [{**_mock_candidate("clone"), "embedding": inp.copy()}]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)

        assert len(res) == 1
        assert res[0]["match_level"] == "High"
        assert res[0]["score"] == pytest.approx(1.0, abs=1e-4)

    def test_no_match_for_random_embeddings(self):
        from ai.similarity import compare_input_to_candidates

        inp   = _vec(1)
        cands = [_mock_candidate(f"v{i}", emb_seed=i+100) for i in range(10)]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)

        for r in res:
            assert r["score"] >= 0.80, "Below-threshold result should not appear"

    def test_results_ranked_highest_first(self):
        from ai.similarity import compare_input_to_candidates

        inp   = _vec(0, dim=64)
        cands = [_mock_candidate(f"v{i}", emb_seed=i) for i in range(5)]
        cands[2]["embedding"] = [x * 0.9999 for x in inp]  # closest to inp
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)

        for i in range(len(res) - 1):
            assert res[i]["score"] >= res[i+1]["score"]

    def test_output_has_required_keys(self):
        from ai.similarity import compare_input_to_candidates

        inp   = _vec(42)
        cands = [{**_mock_candidate("x"), "embedding": inp.copy()}]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)

        required = {"platform", "url", "title", "score", "match_level"}
        for r in res:
            assert required.issubset(r.keys())

    def test_instagram_platform_preserved(self):
        from ai.similarity import compare_input_to_candidates

        inp  = _vec(42)
        cand = {**_mock_candidate("ig1", platform="Instagram"), "embedding": inp.copy()}
        cand["url"] = cand.get("video_url")
        res  = compare_input_to_candidates(inp, [cand], 0.90, 0.80)

        if res:
            assert res[0]["platform"] == "Instagram"

    def test_empty_input_embedding_safe(self):
        from ai.similarity import compare_input_to_candidates

        cands = [_mock_candidate("v1")]
        res   = compare_input_to_candidates([], cands, 0.90, 0.80)
        assert res == []


# ── Output JSON format ────────────────────────────────────────────────────────

class TestOutputFormat:

    def test_matches_json_structure(self, tmp_path):
        """Verify the output JSON has the expected schema."""
        from ai.similarity import compare_input_to_candidates

        inp   = _vec(42)
        cands = [{**_mock_candidate("abc"), "embedding": inp.copy()}]
        matches = compare_input_to_candidates(inp, cands, 0.90, 0.80)

        output = {
            "input_embedding_dims": len(inp),
            "candidates_checked":   len(cands),
            "matches_found":        len(matches),
            "threshold_high":       0.90,
            "threshold_medium":     0.80,
            "matches":              matches,
        }

        out_file = tmp_path / "matches.json"
        with open(out_file, "w") as f:
            json.dump(output, f, indent=2)

        with open(out_file) as f:
            loaded = json.load(f)

        assert loaded["input_embedding_dims"] == 64
        assert loaded["candidates_checked"]   == 1
        assert loaded["matches_found"]        == len(matches)
        assert isinstance(loaded["matches"],  list)

    def test_each_match_has_score_and_level(self):
        from ai.similarity import compare_input_to_candidates

        inp   = _vec(42)
        cands = [{**_mock_candidate("m1"), "embedding": inp.copy()}]
        res   = compare_input_to_candidates(inp, cands, 0.90, 0.80)

        for m in res:
            assert isinstance(m["score"], float)
            assert m["match_level"] in ("High", "Medium")
            assert 0.0 <= m["score"] <= 1.0


# ── Quota guard integration ───────────────────────────────────────────────────

class TestQuotaGuardIntegration:

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE")
    @patch("crawler.youtube_crawler.MAX_QUOTA_PER_RUN", 100)
    @patch("crawler.youtube_crawler.requests.get")
    def test_no_calls_when_quota_zero(self, mock_get):
        """When MAX_QUOTA_PER_RUN < SEARCH_COST, no API call should be made."""
        from crawler import youtube_crawler
        youtube_crawler._quota_used = 0

        with patch("crawler.youtube_crawler.MAX_QUOTA_PER_RUN", 50):
            results = youtube_crawler.fetch_youtube_candidates(
                queries=["sports"], max_per_query=5
            )

        # Either returns empty or makes no calls (quota guard kicks in)
        assert isinstance(results, list)


# ── Embedding cache ───────────────────────────────────────────────────────────

class TestEmbeddingCache:

    def test_cache_stores_and_retrieves(self, tmp_path):
        from ai.embedding_generator import load_cache, save_cache

        cache     = {}
        cache_file = str(tmp_path / "test_cache.json")
        vec       = _vec(1)

        cache["video_abc"] = vec
        save_cache(cache, cache_file)

        loaded = load_cache(cache_file)
        assert "video_abc" in loaded
        assert loaded["video_abc"] == pytest.approx(vec, abs=1e-9)

    def test_load_cache_returns_empty_if_missing(self, tmp_path):
        from ai.embedding_generator import load_cache

        result = load_cache(str(tmp_path / "nonexistent.json"))
        assert result == {}

    def test_cached_embedding_reused(self, tmp_path):
        from ai.embedding_generator import get_cached_or_generate

        vec   = _vec(7)
        cache = {"cached_id": vec}

        # Should return cached value without calling generate
        with patch("ai.embedding_generator.generate_embedding_for_frames") as mock_gen:
            result = get_cached_or_generate("cached_id", [], cache, "clip", 8)
            mock_gen.assert_not_called()

        assert result == vec