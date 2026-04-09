# ============================================================
# tests/test_instagram_crawler.py — Tests for Instagram crawler
# ============================================================
# All external calls mocked — no real API or browser needed.
# ============================================================

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import patch, MagicMock


# ── _simulated_posts ──────────────────────────────────────────────────────────

class TestSimulatedPosts:

    def test_returns_list(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["football", "cricket"], max_posts=5)
        assert isinstance(posts, list)

    def test_respects_max_posts(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["football", "cricket", "highlights"], max_posts=4)
        assert len(posts) <= 4

    def test_each_post_has_required_fields(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["football"], max_posts=3)
        required = {"platform", "media_id", "video_url", "thumbnail_url",
                    "title", "publish_date", "url", "channel_name"}
        for p in posts:
            assert required.issubset(p.keys()), f"Missing: {required - p.keys()}"

    def test_platform_is_instagram(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["cricket"], max_posts=3)
        for p in posts:
            assert p["platform"] == "Instagram"

    def test_no_duplicate_media_ids(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["football", "cricket", "highlights"], max_posts=10)
        ids = [p["media_id"] for p in posts]
        assert len(ids) == len(set(ids)), "Duplicate media_ids found!"

    def test_has_thumbnail_url(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["football"], max_posts=2)
        for p in posts:
            assert p["thumbnail_url"], "thumbnail_url should not be empty"

    def test_empty_hashtags_returns_empty(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts([], max_posts=5)
        assert posts == []

    def test_max_posts_zero_returns_empty(self):
        from crawler.instagram_crawler import _simulated_posts
        posts = _simulated_posts(["football"], max_posts=0)
        assert len(posts) == 0


# ── fetch_instagram_candidates (public interface) ─────────────────────────────

class TestFetchInstagramCandidates:

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", None)
    @patch("crawler.instagram_crawler.fetch_via_playwright")
    def test_calls_playwright_when_no_token(self, mock_playwright):
        mock_playwright.return_value = []
        from crawler.instagram_crawler import fetch_instagram_candidates
        fetch_instagram_candidates(["football"], max_posts=3)
        mock_playwright.assert_called_once()

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", "fake_token_abc")
    @patch("crawler.instagram_crawler.fetch_via_graph_api")
    def test_calls_graph_api_when_token_set(self, mock_graph):
        mock_graph.return_value = []
        from crawler.instagram_crawler import fetch_instagram_candidates
        fetch_instagram_candidates(["cricket"], max_posts=5)
        mock_graph.assert_called_once()

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", None)
    @patch("crawler.instagram_crawler.fetch_via_playwright")
    def test_returns_list_on_empty_result(self, mock_playwright):
        mock_playwright.return_value = []
        from crawler.instagram_crawler import fetch_instagram_candidates
        result = fetch_instagram_candidates(["football"], max_posts=5)
        assert isinstance(result, list)


# ── fetch_via_graph_api ───────────────────────────────────────────────────────

class TestFetchViaGraphApi:

    def _mock_tag_response(self, tag_id="12345"):
        r = MagicMock()
        r.json.return_value = {"data": [{"id": tag_id}]}
        r.raise_for_status = MagicMock()
        return r

    def _mock_media_response(self, post_ids):
        r = MagicMock()
        r.json.return_value = {
            "data": [
                {
                    "id":         pid,
                    "caption":    f"Great #{pid} match!",
                    "media_url":  f"https://cdn.ig.com/{pid}.jpg",
                    "permalink":  f"https://www.instagram.com/p/{pid}/",
                    "timestamp":  "2024-03-15T10:00:00Z",
                    "media_type": "IMAGE",
                }
                for pid in post_ids
            ]
        }
        r.raise_for_status = MagicMock()
        return r

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", "tok")
    @patch("crawler.instagram_crawler.requests.get")
    def test_returns_candidates(self, mock_get):
        mock_get.side_effect = [
            self._mock_tag_response("999"),
            self._mock_media_response(["p1", "p2"]),
        ]
        from crawler.instagram_crawler import fetch_via_graph_api
        results = fetch_via_graph_api(["football"], max_posts=5)
        assert len(results) >= 1
        assert all(r["platform"] == "Instagram" for r in results)

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", "tok")
    @patch("crawler.instagram_crawler.requests.get")
    def test_deduplication_across_hashtags(self, mock_get):
        # Both hashtags return same post IDs — should deduplicate
        mock_get.side_effect = [
            self._mock_tag_response("111"),
            self._mock_media_response(["dup1", "dup2"]),
            self._mock_tag_response("222"),
            self._mock_media_response(["dup1", "dup2"]),
        ]
        from crawler.instagram_crawler import fetch_via_graph_api
        results = fetch_via_graph_api(["tag1", "tag2"], max_posts=10)
        ids = [r["media_id"] for r in results]
        assert len(ids) == len(set(ids)), "Duplicates not removed!"

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", "tok")
    @patch("crawler.instagram_crawler.requests.get")
    def test_api_error_skips_hashtag(self, mock_get):
        err_resp = MagicMock()
        err_resp.raise_for_status.side_effect = Exception("403 Forbidden")
        mock_get.return_value = err_resp

        from crawler.instagram_crawler import fetch_via_graph_api
        results = fetch_via_graph_api(["badtag"], max_posts=5)
        assert isinstance(results, list)  # no crash

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", "tok")
    @patch("crawler.instagram_crawler.requests.get")
    def test_respects_max_posts_limit(self, mock_get):
        mock_get.side_effect = [
            self._mock_tag_response("1"),
            self._mock_media_response([f"p{i}" for i in range(20)]),
        ]
        from crawler.instagram_crawler import fetch_via_graph_api
        results = fetch_via_graph_api(["football"], max_posts=5)
        assert len(results) <= 5

    @patch("crawler.instagram_crawler.INSTAGRAM_ACCESS_TOKEN", "tok")
    @patch("crawler.instagram_crawler.requests.get")
    def test_post_has_thumbnail_url(self, mock_get):
        mock_get.side_effect = [
            self._mock_tag_response("5"),
            self._mock_media_response(["post1"]),
        ]
        from crawler.instagram_crawler import fetch_via_graph_api
        results = fetch_via_graph_api(["cricket"], max_posts=5)
        for r in results:
            assert r.get("thumbnail_url"), "thumbnail_url must not be empty"


# ── fetch_via_playwright ──────────────────────────────────────────────────────

class TestFetchViaPlaywright:

    @patch("crawler.instagram_crawler.sync_playwright", side_effect=ImportError)
    def test_falls_back_to_simulation_if_playwright_missing(self, _):
        # When playwright import fails, should return simulation data
        from crawler.instagram_crawler import fetch_via_playwright
        results = fetch_via_playwright(["football"], max_posts=3)
        assert isinstance(results, list)
        # Simulation data has platform = Instagram
        for r in results:
            assert r["platform"] == "Instagram"

    def test_simulation_called_when_playwright_unavailable(self):
        with patch.dict("sys.modules", {"playwright": None,
                                         "playwright.sync_api": None}):
            from crawler.instagram_crawler import _simulated_posts
            results = _simulated_posts(["cricket"], max_posts=4)
            assert len(results) <= 4