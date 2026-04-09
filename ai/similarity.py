# ============================================================
# ai/similarity.py — Similarity metrics + funnel matching
# ============================================================
# Changes from v1:
#   • Added phash_similarity() — Stage-1 cheap pre-filter
#   • compare_input_to_candidates() now uses 3-stage funnel:
#       Stage 1: pHash  (< 1ms, kills ~70% of candidates)
#       Stage 2: CLIP on thumbnail (kills another ~15%)
#       Stage 3: CLIP on full video frames (only ~15% reach here)
# ============================================================

import math
import logging

logger = logging.getLogger(__name__)


# ── Cosine similarity ─────────────────────────────────────────────────────────

def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """Cosine similarity. Returns 0.0–1.0."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) != len(vec_b):
        n     = max(len(vec_a), len(vec_b))
        vec_a = vec_a + [0.0] * (n - len(vec_a))
        vec_b = vec_b + [0.0] * (n - len(vec_b))
    dot   = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return round(dot / (mag_a * mag_b), 6)


# ── Stage-1: Perceptual hash pre-filter ──────────────────────────────────────

def phash_similarity(img_path_a: str, img_path_b: str) -> float:
    """
    Perceptual hash similarity between two images.
    ~64-bit fingerprint comparison — extremely fast (< 1ms per pair).
    Returns 0.0 (different) to 1.0 (identical).

    Requires: pip install imagehash Pillow
    Falls back to 1.0 (pass-through) if imagehash is not installed,
    so the pipeline keeps working without it.
    """
    try:
        import imagehash
        from PIL import Image
        h_a = imagehash.phash(Image.open(img_path_a))
        h_b = imagehash.phash(Image.open(img_path_b))
        distance = h_a - h_b       # Hamming distance: 0 = identical, 64 = different
        return round(1.0 - (distance / 64.0), 4)
    except ImportError:
        logger.debug("imagehash not installed — skipping pHash filter")
        return 1.0   # pass everything through
    except Exception as e:
        logger.debug(f"pHash error: {e}")
        return 1.0   # on error, don't block


# ── Match classification ──────────────────────────────────────────────────────

def classify_match(score: float,
                   threshold_high: float = 0.90,
                   threshold_medium: float = 0.80):
    if score >= threshold_high:   return "High"
    if score >= threshold_medium: return "Medium"
    return None


# ── 3-stage funnel comparison ────────────────────────────────────────────────

def compare_input_to_candidates(
    input_embedding:   list,
    candidates:        list,
    threshold_high:    float = 0.90,
    threshold_medium:  float = 0.80,
    phash_gate:        float = 0.60,
    thumbnail_clip_gate: float = 0.75,
    input_keyframe:    str = None,      # path to one keyframe from YOUR video
) -> list:
    """
    3-stage funnel comparison. Each stage kills cheap-to-detect non-matches
    before reaching the expensive stage.

    Stage 1 — pHash on thumbnail      (free, < 1ms each)
    Stage 2 — CLIP on thumbnail       (fast, ~50ms each)
    Stage 3 — CLIP on full video      (slow, uses pre-built embedding)

    Args:
        input_embedding:    Precomputed embedding of your original video.
        candidates:         List of candidate dicts. Must have:
                              embedding (Stage 3), thumbnail_path (Stages 1+2).
        threshold_high:     Flag as piracy above this.
        threshold_medium:   Flag as medium match above this.
        phash_gate:         Candidates below this pHash score are dropped (Stage 1).
        thumbnail_clip_gate: Candidates below this thumbnail CLIP score dropped (Stage 2).
        input_keyframe:     Path to a keyframe from your input video (for Stages 1+2).

    Returns:
        Sorted list of match dicts (highest score first).
    """
    results = []
    stats   = {"phash_killed": 0, "thumb_killed": 0, "full_compared": 0}

    for candidate in candidates:
        media_id      = candidate.get("media_id", "?")
        thumb_path    = candidate.get("thumbnail_path")   # local path
        full_embedding = candidate.get("embedding")
        title         = candidate.get("title", "")[:45]

        # ── Stage 1: pHash pre-filter ─────────────────────────────────────
        if input_keyframe and thumb_path:
            ph_score = phash_similarity(input_keyframe, thumb_path)
            if ph_score < phash_gate:
                stats["phash_killed"] += 1
                logger.debug(f"  ✂️  pHash {ph_score:.3f} < {phash_gate} — skip {media_id}")
                continue
            logger.debug(f"  ✅ pHash {ph_score:.3f} — passed Stage 1: {title}")

        # ── Stage 2: Thumbnail CLIP similarity ───────────────────────────
        thumb_embedding = candidate.get("thumbnail_embedding")
        if thumb_embedding and input_embedding:
            th_score = cosine_similarity(input_embedding, thumb_embedding)
            if th_score < thumbnail_clip_gate:
                stats["thumb_killed"] += 1
                logger.debug(f"  ✂️  Thumb CLIP {th_score:.3f} < {thumbnail_clip_gate} — skip {media_id}")
                continue
            logger.debug(f"  ✅ Thumb CLIP {th_score:.3f} — passed Stage 2: {title}")

        # ── Stage 3: Full video CLIP comparison ───────────────────────────
        if not full_embedding:
            logger.debug(f"  ⚠️  No full embedding for {media_id} — skipping Stage 3")
            continue

        score       = cosine_similarity(input_embedding, full_embedding)
        match_level = classify_match(score, threshold_high, threshold_medium)
        stats["full_compared"] += 1

        icon = "🚨" if match_level == "High" else "⚠️ " if match_level == "Medium" else "✅"
        logger.info(f"  {icon} Score={score:.4f} [{match_level or 'No match'}] {title}")

        if match_level:
            results.append({
                "platform":      candidate.get("platform"),
                "url":           candidate.get("video_url") or candidate.get("url"),
                "title":         candidate.get("title", "N/A"),
                "score":         score,
                "match_level":   match_level,
                "publish_date":  candidate.get("publish_date", ""),
                "channel_name":  candidate.get("channel_name", ""),
                "thumbnail_url": candidate.get("thumbnail_url", ""),
            })

    total = len(candidates)
    logger.info(
        f"\n📊 Funnel stats ({total} candidates):\n"
        f"   Stage 1 (pHash)      killed: {stats['phash_killed']}\n"
        f"   Stage 2 (thumb CLIP) killed: {stats['thumb_killed']}\n"
        f"   Stage 3 (full CLIP)  ran on: {stats['full_compared']}\n"
        f"   Matches found: {len(results)}"
    )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results