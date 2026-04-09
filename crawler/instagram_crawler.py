# ============================================================
# crawler/instagram_crawler.py — Instagram Graph API crawler
# ============================================================
# Uses the real Instagram Graph API with the token from config.py.
# Falls back to Playwright → simulation if token is missing/invalid.
#
# Graph API flow:
#   1. GET /me              → verify token + get user info
#   2. GET /ig-hashtag-search → get hashtag object ID
#   3. GET /{hashtag_id}/recent_media → get post list
#   4. GET /{media_id}      → get full post details + thumbnail
#
# Bugs fixed vs previous version:
#   BUG 1 — Variable shadowing: list comp `[p for p in ...]` inside
#            `with sync_playwright() as p:` block overwrote the
#            playwright context variable, crashing on every URL parse.
#            Fixed: renamed loop var to `part`.
#   BUG 2 — String "None" comparison: token check used
#            `!= "None"` (string) instead of `is not None` (Python None),
#            so a real token was blocked by this guard.
#            Fixed: proper None check.
#   BUG 3 — requests imported locally in every function (5 times).
#            Moved to a single top-level import.
# ============================================================

import logging
import sys
import os
import time
import requests                    # single top-level import (was repeated 5×)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import (
    INSTAGRAM_ACCESS_TOKEN,
    INSTAGRAM_USER_ID,
    INSTAGRAM_HASHTAGS,
    MAX_INSTAGRAM_POSTS,
    GRAPH_API_BASE,
)

logger = logging.getLogger(__name__)


# ── Token verification ────────────────────────────────────────────────────────

def verify_token() -> dict:
    """
    Verify the Instagram access token and return account info.
    Returns {"id": "...", "name": "..."} on success, {} on failure.
    """
    try:
        r = requests.get(
            f"{GRAPH_API_BASE}/me",
            params={
                "fields":       "id,name,username",
                "access_token": INSTAGRAM_ACCESS_TOKEN,
            },
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            logger.error(f"Token error: {data['error'].get('message', 'unknown')}")
            return {}
        logger.info(
            f"Token valid — account: "
            f"{data.get('username', data.get('name', data.get('id')))}"
        )
        return data
    except Exception as e:
        logger.error(f"Token verification failed: {e}")
        return {}


# ── Business account ID discovery ────────────────────────────────────────────

def get_instagram_account_id() -> str:
    """
    Return the Instagram Business/Creator account ID.
    Uses INSTAGRAM_USER_ID from config if set, otherwise auto-discovers
    it via the linked Facebook Page.
    Returns the ID string, or "" on failure.
    """
    # If already set in config, use it directly
    if (
        INSTAGRAM_USER_ID
        and INSTAGRAM_USER_ID != "YOUR_INSTAGRAM_USER_ID_HERE"
    ):
        return INSTAGRAM_USER_ID

    # Auto-discover via /me/accounts → linked Facebook Pages → IG account
    try:
        r = requests.get(
            f"{GRAPH_API_BASE}/me/accounts",
            params={"access_token": INSTAGRAM_ACCESS_TOKEN},
            timeout=15,
        )
        r.raise_for_status()
        pages = r.json().get("data", [])

        if not pages:
            logger.warning(
                "No linked Pages found. "
                "Hashtag search requires a Facebook Page linked to an "
                "Instagram Business/Creator account."
            )
            return ""

        for page in pages:
            page_token = page.get("access_token", INSTAGRAM_ACCESS_TOKEN)
            page_id    = page.get("id", "")

            r2 = requests.get(
                f"{GRAPH_API_BASE}/{page_id}",
                params={
                    "fields":       "instagram_business_account",
                    "access_token": page_token,
                },
                timeout=15,
            )
            r2.raise_for_status()
            ig_acct = r2.json().get("instagram_business_account", {})

            if ig_acct.get("id"):
                logger.info(f"Instagram Business account ID: {ig_acct['id']}")
                return ig_acct["id"]

    except Exception as e:
        logger.error(f"Could not auto-discover Instagram account ID: {e}")

    return ""


# ── Hashtag search ────────────────────────────────────────────────────────────

def get_hashtag_id(tag: str, ig_user_id: str) -> str:
    """
    Look up the Instagram internal ID for a hashtag.
    Required before calling recent_media for that hashtag.
    Returns hashtag ID string, or "" on failure.
    """
    try:
        r = requests.get(
            f"{GRAPH_API_BASE}/ig-hashtag-search",
            params={
                "user_id":      ig_user_id,
                "q":            tag,
                "access_token": INSTAGRAM_ACCESS_TOKEN,
            },
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()

        if "error" in data:
            logger.warning(
                f"  Hashtag search error for #{tag}: "
                f"{data['error'].get('message', 'unknown')}"
            )
            return ""

        items = data.get("data", [])
        if not items:
            logger.warning(f"  No hashtag ID found for #{tag}")
            return ""

        return items[0].get("id", "")

    except Exception as e:
        logger.error(f"  Hashtag search failed for #{tag}: {e}")
        return ""


# ── Recent media fetch ────────────────────────────────────────────────────────

def get_recent_media(hashtag_id: str, ig_user_id: str,
                     limit: int = 10) -> list:
    """
    Fetch recent posts for a hashtag ID.
    Returns list of raw media dicts from the Graph API.
    """
    try:
        r = requests.get(
            f"{GRAPH_API_BASE}/{hashtag_id}/recent_media",
            params={
                "user_id":      ig_user_id,
                "fields":       (
                    "id,caption,media_type,media_url,"
                    "thumbnail_url,permalink,timestamp"
                ),
                "access_token": INSTAGRAM_ACCESS_TOKEN,
                "limit":        limit,
            },
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()

        if "error" in data:
            logger.warning(
                f"  recent_media error: {data['error'].get('message', 'unknown')}"
            )
            return []

        return data.get("data", [])

    except Exception as e:
        logger.error(f"  recent_media fetch failed: {e}")
        return []


# ── Per-media detail fetch ────────────────────────────────────────────────────

def get_media_details(media_id: str) -> dict:
    """
    Fetch full details for a single media item.
    Needed because recent_media sometimes omits thumbnail_url.
    Returns media dict, or {} on failure.
    """
    try:
        r = requests.get(
            f"{GRAPH_API_BASE}/{media_id}",
            params={
                "fields": (
                    "id,caption,media_type,media_url,"
                    "thumbnail_url,permalink,timestamp,username"
                ),
                "access_token": INSTAGRAM_ACCESS_TOKEN,
            },
            timeout=15,
        )
        r.raise_for_status()
        return r.json()

    except Exception as e:
        logger.debug(f"  Could not fetch details for {media_id}: {e}")
        return {}


# ── Main Graph API fetcher ────────────────────────────────────────────────────

def fetch_via_graph_api(hashtags: list, max_posts: int) -> list:
    """
    Fetch Instagram posts via the real Graph API.

    Steps:
      1. Verify token
      2. Get/discover Instagram Business account ID
      3. For each hashtag → get hashtag ID → get recent_media
      4. For videos: prefer thumbnail_url, fall back to media_url
      5. Deduplicate across hashtags
    """
    # Step 1: verify token
    acct = verify_token()
    if not acct:
        logger.error("Instagram token invalid or expired — falling back")
        return []

    # Step 2: get Instagram Business account ID
    ig_user_id = get_instagram_account_id()
    if not ig_user_id:
        logger.warning(
            "Could not find Instagram Business account ID.\n"
            "  Fix: run python get_instagram_user_id.py\n"
            "  Then set INSTAGRAM_USER_ID in utils/config.py"
        )
        return []

    candidates = []
    seen_ids   = set()

    # Step 3: search each hashtag
    for tag in hashtags:
        if len(candidates) >= max_posts:
            break

        logger.info(f"  Searching #{tag} ...")

        hashtag_id = get_hashtag_id(tag, ig_user_id)
        if not hashtag_id:
            continue

        media_items = get_recent_media(hashtag_id, ig_user_id, limit=max_posts)
        logger.info(f"  #{tag} → {len(media_items)} posts found")

        for item in media_items:
            if len(candidates) >= max_posts:
                break

            media_id = item.get("id")
            if not media_id or media_id in seen_ids:
                continue
            seen_ids.add(media_id)

            media_type = item.get("media_type", "IMAGE")
            media_url  = item.get("media_url", "")

            # Step 4: pick the best thumbnail
            # VIDEO → thumbnail_url is the cover frame (best for CLIP)
            # IMAGE → media_url is the image itself
            # If missing → fetch full details for this post
            thumb = item.get("thumbnail_url") or item.get("media_url", "")
            if not thumb:
                details   = get_media_details(media_id)
                thumb     = (
                    details.get("thumbnail_url")
                    or details.get("media_url", "")
                )
                media_url = media_url or details.get("media_url", "")

            candidates.append({
                "platform":      "Instagram",
                "media_id":      media_id,
                "video_url":     media_url if media_type == "VIDEO" else "",
                "thumbnail_url": thumb,
                "title":         (item.get("caption") or "")[:120],
                "publish_date":  item.get("timestamp", ""),
                "url":           item.get(
                    "permalink",
                    f"https://www.instagram.com/p/{media_id}/"
                ),
                "channel_name":  item.get("username", ""),
                "media_type":    media_type,
            })

        time.sleep(0.5)   # polite rate limiting between hashtag calls

    logger.info(f"  Instagram Graph API: {len(candidates)} candidates fetched")
    return candidates


# ── Playwright fallback ───────────────────────────────────────────────────────

def fetch_via_playwright(hashtags: list, max_posts: int) -> list:
    """Headless browser fallback when Graph API is unavailable."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.warning("Playwright not installed — using simulation")
        logger.warning("Install: pip install playwright && playwright install chromium")
        return _simulated_posts(hashtags, max_posts)

    candidates = []
    seen_ids   = set()

    with sync_playwright() as pw:               # renamed: pw (not p) — avoids
        browser = pw.chromium.launch(           # shadowing the list-comp variable
            headless=True
        )
        page = browser.new_page(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )

        for tag in hashtags:
            if len(candidates) >= max_posts:
                break

            url = f"https://www.instagram.com/explore/tags/{tag}/"
            logger.info(f"  Playwright: {url}")

            try:
                page.goto(url, timeout=25000, wait_until="domcontentloaded")
                page.wait_for_timeout(3000)

                post_links = page.query_selector_all("a[href*='/p/']")
                if not post_links:
                    post_links = page.query_selector_all("article a")

                for el in post_links[:max_posts]:
                    href = el.get_attribute("href") or ""

                    # BUG FIX: renamed loop var from `p` to `part`
                    # Old (buggy): [p for p in href...] — shadowed playwright `pw`
                    # New (fixed): [part for part in href...]
                    parts   = [
                        part for part in href.strip("/").split("/") if part
                    ]
                    post_id = parts[-1] if parts else ""

                    if not post_id or post_id in seen_ids:
                        continue
                    seen_ids.add(post_id)

                    img_el = el.query_selector("img")
                    thumb  = img_el.get_attribute("src") if img_el else ""
                    alt    = img_el.get_attribute("alt") if img_el else ""

                    candidates.append({
                        "platform":      "Instagram",
                        "media_id":      post_id,
                        "video_url":     "",
                        "thumbnail_url": thumb or "",
                        "title":         (alt or "")[:120],
                        "publish_date":  "",
                        "url":           f"https://www.instagram.com{href}",
                        "channel_name":  "",
                        "media_type":    "IMAGE",
                    })

            except Exception as e:
                logger.error(f"  Playwright error for #{tag}: {e}")

            time.sleep(1.5)   # rate limit between hashtag page loads

        browser.close()

    if not candidates:
        logger.warning("Playwright returned no posts — using simulation")
        return _simulated_posts(hashtags, max_posts)

    return candidates


# ── Simulation fallback ───────────────────────────────────────────────────────

def _simulated_posts(hashtags: list, max_posts: int) -> list:
    """
    Deterministic mock posts for testing when no API/browser is available.
    Always returns posts with valid thumbnail_url so Stage-1 pHash can run.
    """
    logger.warning("Using Instagram SIMULATION mode (no real data)")
    posts    = []
    seen_ids = set()

    for tag in hashtags:
        for j in range(3):
            post_id = f"sim_{tag}_{j}"
            if post_id in seen_ids or len(posts) >= max_posts:
                break
            seen_ids.add(post_id)
            posts.append({
                "platform":      "Instagram",
                "media_id":      post_id,
                "video_url":     "",
                "thumbnail_url": f"https://picsum.photos/seed/{tag}{j}/320/320",
                "title":         f"#{tag} sports clip {j + 1} [SIMULATED]",
                "publish_date":  "2024-01-01T00:00:00Z",
                "url":           f"https://www.instagram.com/p/{post_id}/",
                "channel_name":  "simulated_account",
                "media_type":    "IMAGE",
            })

    return posts[:max_posts]


# ── Public interface ──────────────────────────────────────────────────────────

def fetch_instagram_candidates(
    hashtags:  list = None,
    max_posts: int  = None,
) -> list:
    """
    Fetch Instagram candidates using the best available method:
      1. Graph API  — if INSTAGRAM_ACCESS_TOKEN is set in config.py
      2. Playwright — headless browser (no token needed)
      3. Simulation — always works, returns deterministic mock data

    Returns:
        List of candidate dicts with platform, media_id,
        thumbnail_url, video_url, title, url, publish_date.
    """
    hashtags  = hashtags  or INSTAGRAM_HASHTAGS
    max_posts = max_posts or MAX_INSTAGRAM_POSTS

    # BUG FIX: was `!= "None"` (string comparison) — now correct Python None check
    token_is_set = (
        INSTAGRAM_ACCESS_TOKEN is not None
        and INSTAGRAM_ACCESS_TOKEN != "YOUR_INSTAGRAM_ACCESS_TOKEN_HERE"
        and len(INSTAGRAM_ACCESS_TOKEN) > 20   # sanity: real tokens are long
    )

    if token_is_set:
        logger.info("Instagram: using Graph API (token configured)")
        results = fetch_via_graph_api(hashtags, max_posts)
        if results:
            return results
        logger.warning("Graph API returned no results — trying Playwright fallback")

    logger.info("Instagram: trying Playwright")
    return fetch_via_playwright(hashtags, max_posts)