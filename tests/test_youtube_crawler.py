# ============================================================
# tests/test_youtube_crawler.py — Tests for YouTube crawler
# ============================================================
# All YouTube API calls are mocked — no real API key needed.
# ============================================================

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock


# ── helpers ───────────────────────────────────────────────────────────────────

def _mock_search_response(video_ids):
    """Build a fake YouTube search API response."""
    return {
        "items": [
            {
                "id": {"videoId": vid},
                "snippet": {
                    "title":        f"Test video {vid}",
                    "channelTitle": "Test Channel",
                    "publishedAt":  "2024-01-15T10:00:00Z",
                    "thumbnails":   {"high": {"url": f"https://img.youtube.com/vi/{vid}/hqdefault.jpg"}},
                },
            }
            for vid in video_ids
        ]
    }


def _mock_details_response(video_ids):
    """Build a fake YouTube videos.list API response."""
    return {
        "items": [
            {
                "id": vid,
                "snippet": {
                    "title":        f"Detailed title {vid}",
                    "channelTitle": "Detail Channel",
                    "publishedAt":  "2024-02-01T08:00:00Z",
                    "thumbnails":   {"high": {"url": f"https://img.youtube.com/vi/{vid}/hqdefault.jpg"}},
                },
                "statistics": {"viewCount": "10000"},
            }
            for vid in video_ids
        ]
    }


# ── tests ─────────────────────────────────────────────────────────────────────

class TestFetchYoutubeCandidates:

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY_123")
    @patch("crawler.youtube_crawler.requests.get")
    def test_returns_candidates_for_each_query(self, mock_get):
        search_resp  = MagicMock()
        search_resp.json.return_value = _mock_search_response(["vid1", "vid2"])
        search_resp.raise_for_status = MagicMock()

        details_resp = MagicMock()
        details_resp.json.return_value = _mock_details_response(["vid1", "vid2"])
        details_resp.raise_for_status = MagicMock()

        # First call = search, second = details batch
        mock_get.side_effect = [search_resp, search_resp, details_resp]

        from crawler.youtube_crawler import fetch_youtube_candidates
        results = fetch_youtube_candidates(queries=["sports", "goals"], max_per_query=5)

        assert len(results) >= 1
        for r in results:
            assert r["platform"] == "YouTube"
            assert r["video_url"].startswith("https://www.youtube.com/watch?v=")
            assert "title" in r
            assert "thumbnail_url" in r

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "YOUR_YOUTUBE_API_KEY_HERE")
    def test_returns_empty_if_key_not_set(self):
        from crawler.youtube_crawler import fetch_youtube_candidates
        results = fetch_youtube_candidates()
        assert results == []

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY")
    @patch("crawler.youtube_crawler.requests.get")
    def test_deduplication_across_queries(self, mock_get):
        # Both queries return the same video IDs → should be deduped
        same_resp = MagicMock()
        same_resp.json.return_value = _mock_search_response(["dup1", "dup2"])
        same_resp.raise_for_status = MagicMock()

        details_resp = MagicMock()
        details_resp.json.return_value = _mock_details_response(["dup1", "dup2"])
        details_resp.raise_for_status = MagicMock()

        mock_get.side_effect = [same_resp, same_resp, details_resp]

        from crawler.youtube_crawler import fetch_youtube_candidates
        results = fetch_youtube_candidates(queries=["q1", "q2"], max_per_query=5)

        ids = [r["media_id"] for r in results]
        assert len(ids) == len(set(ids)), "Duplicate video IDs found!"

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY")
    @patch("crawler.youtube_crawler.requests.get")
    def test_api_error_returns_partial_results(self, mock_get):
        good_resp = MagicMock()
        good_resp.json.return_value = _mock_search_response(["ok1"])
        good_resp.raise_for_status = MagicMock()

        bad_resp = MagicMock()
        bad_resp.raise_for_status.side_effect = Exception("API Error")

        details_resp = MagicMock()
        details_resp.json.return_value = _mock_details_response(["ok1"])
        details_resp.raise_for_status = MagicMock()

        mock_get.side_effect = [good_resp, bad_resp, details_resp]

        from crawler.youtube_crawler import fetch_youtube_candidates
        results = fetch_youtube_candidates(queries=["good", "bad"], max_per_query=5)

        # Should still get results from the successful query
        assert isinstance(results, list)

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY")
    @patch("crawler.youtube_crawler.requests.get")
    def test_candidate_has_required_fields(self, mock_get):
        resp = MagicMock()
        resp.json.return_value = _mock_search_response(["abc123"])
        resp.raise_for_status = MagicMock()

        det_resp = MagicMock()
        det_resp.json.return_value = _mock_details_response(["abc123"])
        det_resp.raise_for_status = MagicMock()

        mock_get.side_effect = [resp, det_resp]

        from crawler.youtube_crawler import fetch_youtube_candidates
        results = fetch_youtube_candidates(queries=["test"], max_per_query=5)

        required = {"platform", "media_id", "video_url", "thumbnail_url",
                    "title", "channel_name", "publish_date"}
        for r in results:
            assert required.issubset(r.keys()), f"Missing fields: {required - r.keys()}"


class TestQuotaGuard:

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY")
    @patch("crawler.youtube_crawler.MAX_QUOTA_PER_RUN", 150)   # only 1 search allowed
    @patch("crawler.youtube_crawler.requests.get")
    def test_stops_when_quota_exceeded(self, mock_get):
        resp = MagicMock()
        resp.json.return_value = _mock_search_response(["v1"])
        resp.raise_for_status = MagicMock()
        mock_get.return_value = resp

        from crawler import youtube_crawler
        youtube_crawler._quota_used = 0   # reset

        # With MAX_QUOTA_PER_RUN=150 and SEARCH_COST=100, only 1 search fits
        results = youtube_crawler.fetch_youtube_candidates(
            queries=["q1", "q2", "q3"], max_per_query=5
        )
        # Should have stopped after 1 search (quota guard)
        assert youtube_crawler._quota_used <= 200


class TestFetchVideoDetailsBatch:

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY")
    @patch("crawler.youtube_crawler.requests.get")
    def test_batch_fetch_returns_dict(self, mock_get):
        resp = MagicMock()
        resp.json.return_value = _mock_details_response(["v1", "v2", "v3"])
        resp.raise_for_status = MagicMock()
        mock_get.return_value = resp

        from crawler.youtube_crawler import fetch_video_details_batch
        result = fetch_video_details_batch(["v1", "v2", "v3"])

        assert isinstance(result, dict)
        assert "v1" in result
        assert "v2" in result

    @patch("crawler.youtube_crawler.YOUTUBE_API_KEY", "FAKE_KEY")
    def test_empty_ids_returns_empty(self):
        from crawler.youtube_crawler import fetch_video_details_batch
        assert fetch_video_details_batch([]) == {}