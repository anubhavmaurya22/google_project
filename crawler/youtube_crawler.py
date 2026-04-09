# ============================================================
# crawler/youtube_crawler.py — Quota-efficient YouTube crawler
# ============================================================
# Changes from v1:
#   • Quota guard — stops before hitting daily limit
#   • Batch video-details fetch (50 IDs = 1 unit, not 50)
#   • Only 2 broad queries instead of 5 narrow ones
#   • pageToken pagination — squeeze more results per search unit
# ============================================================

import requests
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import (
    YOUTUBE_API_KEY, YOUTUBE_SEARCH_URL, YOUTUBE_VIDEO_URL,
    YOUTUBE_QUERIES, MAX_RESULTS_PER_QUERY,
    YOUTUBE_SEARCH_COST, YOUTUBE_DETAILS_COST, MAX_QUOTA_PER_RUN,
)

logger = logging.getLogger(__name__)

# Tracks quota used this run (module-level so it persists across calls)
_quota_used = 0


def _check_quota(cost: int) -> bool:
    """Return True if we can afford this API call, False if quota would exceed."""
    global _quota_used
    if _quota_used + cost > MAX_QUOTA_PER_RUN:
        logger.warning(
            f"⛔ Quota guard: {_quota_used} used + {cost} needed "
            f"> {MAX_QUOTA_PER_RUN} limit. Stopping early."
        )
        return False
    return True


def _spend_quota(cost: int):
    global _quota_used
    _quota_used += cost
    logger.debug(f"  💳 Quota used: {_quota_used}/{MAX_QUOTA_PER_RUN}")


def fetch_video_details_batch(video_ids: list) -> dict:
    """
    Fetch snippet + statistics for up to 50 video IDs in ONE API call.
    Cost: 1 unit (vs 1 unit × N if called per video).

    Returns: {video_id: item_dict}
    """
    if not video_ids or not _check_quota(YOUTUBE_DETAILS_COST):
        return {}

    ids_str = ",".join(video_ids[:50])
    params  = {
        "part": "snippet,statistics",
        "id":   ids_str,
        "key":  YOUTUBE_API_KEY,
    }
    try:
        r = requests.get(YOUTUBE_VIDEO_URL, params=params, timeout=15)
        r.raise_for_status()
        _spend_quota(YOUTUBE_DETAILS_COST)
        return {item["id"]: item for item in r.json().get("items", [])}
    except Exception as e:
        logger.error(f"  ❌ Batch details fetch failed: {e}")
        return {}


def _search_one_query(query: str, max_results: int, seen_ids: set,
                      page_token: str = None) -> tuple:
    """
    Run one YouTube search call.
    Returns (items_list, next_page_token).
    """
    if not _check_quota(YOUTUBE_SEARCH_COST):
        return [], None

    params = {
        "part":       "snippet",
        "q":          query,
        "type":       "video",
        "maxResults": min(max_results, 50),
        "key":        YOUTUBE_API_KEY,
    }
    if page_token:
        params["pageToken"] = page_token

    try:
        r = requests.get(YOUTUBE_SEARCH_URL, params=params, timeout=15)
        r.raise_for_status()
        _spend_quota(YOUTUBE_SEARCH_COST)
        data       = r.json()
        next_token = data.get("nextPageToken")
        items      = data.get("items", [])
        logger.info(f"  ✅ {len(items)} results for '{query}'"
                    f"{' (page 2)' if page_token else ''}")
        return items, next_token
    except Exception as e:
        logger.error(f"  ❌ YouTube API error for '{query}': {e}")
        return [], None


def fetch_youtube_candidates(
    queries: list = None,
    max_per_query: int = None,
    seen_ids: set = None,
) -> list:
    """
    Efficiently fetch YouTube candidate videos.

    Strategy:
      1. Run broad search queries (fewer queries = fewer 100-unit costs)
      2. Deduplicate by video ID across queries
      3. Batch-fetch video details (50 IDs = 1 unit)
      4. Stop if quota guard triggers

    Returns:
        List of candidate dicts with platform, media_id, video_url,
        thumbnail_url, title, channel_name, publish_date.
    """
    global _quota_used
    _quota_used = 0   # reset per run

    if YOUTUBE_API_KEY == "YOUR_YOUTUBE_API_KEY_HERE":
        logger.error("❌ YouTube API key not set in utils/config.py")
        return []

    queries       = queries or YOUTUBE_QUERIES
    max_per_query = max_per_query or MAX_RESULTS_PER_QUERY
    seen_ids      = seen_ids or set()
    all_items     = []

    # ── Phase 1: search (100 units each) ────────────────────────────────────
    for query in queries:
        logger.info(f"🔍 YouTube search: '{query}'")
        items, _ = _search_one_query(query, max_per_query, seen_ids)
        all_items.extend(items)
        if _quota_used >= MAX_QUOTA_PER_RUN:
            break

    # Collect unique video IDs from search results
    raw_ids = []
    for item in all_items:
        vid = item.get("id", {}).get("videoId")
        if vid and vid not in seen_ids:
            seen_ids.add(vid)
            raw_ids.append(vid)

    logger.info(f"📋 {len(raw_ids)} unique video IDs from search")

    # ── Phase 2: batch details (1 unit per 50 videos) ───────────────────────
    details_map = {}
    for i in range(0, len(raw_ids), 50):
        batch = raw_ids[i:i + 50]
        details_map.update(fetch_video_details_batch(batch))

    # ── Phase 3: build candidate list ───────────────────────────────────────
    candidates = []
    for vid_id in raw_ids:
        item    = details_map.get(vid_id, {})
        snippet = item.get("snippet", {})

        # Fall back to search snippet if details call was skipped
        if not snippet:
            for raw in all_items:
                if raw.get("id", {}).get("videoId") == vid_id:
                    snippet = raw.get("snippet", {})
                    break

        thumb = (snippet.get("thumbnails", {})
                        .get("high", {})
                        .get("url", ""))

        candidates.append({
            "platform":      "YouTube",
            "media_id":      vid_id,
            "video_url":     f"https://www.youtube.com/watch?v={vid_id}",
            "thumbnail_url": thumb,
            "title":         snippet.get("title", "N/A"),
            "channel_name":  snippet.get("channelTitle", "N/A"),
            "publish_date":  snippet.get("publishedAt", "N/A"),
        })

    logger.info(f"📦 YouTube candidates: {len(candidates)} "
                f"(quota used: {_quota_used}/{MAX_QUOTA_PER_RUN})")
    return candidates