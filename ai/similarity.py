# ============================================================
# ai/similarity.py — Adaptive Similarity Metrics & Funnel Matching
# ============================================================

import math
import logging
import random

from utils.config import (
    SUSPICIOUS_KEYWORDS,
    FALLBACK_SAMPLE_RATE,
    PHASH_THRESHOLD,
    FALLBACK_THRESHOLD
)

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


EARLY_EXIT_THRESHOLD = 0.92

def compute_max_similarity(source_embeddings: list, candidate_embeddings: list) -> tuple:
    """
    Frame-level similarity using vectorized computation.
    Bug 1 FIX: O(S x C) Vectorized computation.
    Bug 3 FIX: Missing Embedding Normalization.
    Returns (final_score, similarities_list).
    """
    import numpy as np

    if not source_embeddings or not candidate_embeddings:
        return 0.0, []
    
    # We expect lists of embeddings. Fallback if single flattening happens.
    if isinstance(source_embeddings[0], float):
        source_embeddings = [source_embeddings]
    if isinstance(candidate_embeddings[0], float):
        candidate_embeddings = [candidate_embeddings]

    S = np.array(source_embeddings, dtype=np.float32)
    C = np.array(candidate_embeddings, dtype=np.float32)
    
    # Normalize vectors (IMPORTANT Bug 3 Fix)
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    C = C / np.linalg.norm(C, axis=1, keepdims=True)

    # Vectorized similarity matrix
    similarity_matrix = np.dot(S, C.T)
    similarities = similarity_matrix.flatten().tolist()
    
    # Bug 4 FIX: Early Exit threshold
    if np.max(similarity_matrix) > EARLY_EXIT_THRESHOLD:
        # If we hit an early exit, it's a guaranteed high match
        max_sim = float(np.max(similarity_matrix))
        return max_sim, similarities

    # Top-K pooling for standard matches
    top_k = sorted(similarities, reverse=True)[:3]
    final_score = float(sum(top_k) / len(top_k)) if top_k else 0.0

    return final_score, similarities


# ── Stage-1: Multi-Keyframe pHash ───────────────────────────────────────────

def phash_similarity(thumbnail_image: str, source_keyframes_list: list) -> tuple:
    """
    Computes minimum phash distance across multiple source keyframes.
    Returns (pass_status: bool, min_distance: int)
    """
    try:
        import imagehash
        from PIL import Image
        h_thumb = imagehash.phash(Image.open(thumbnail_image))
        
        distances = []
        for kf in source_keyframes_list:
            h_kf = imagehash.phash(Image.open(kf))
            distances.append(h_thumb - h_kf)
            
        if not distances:
            return True, 0  # Pass if no keyframes to check
            
        min_distance = min(distances)
        return min_distance < PHASH_THRESHOLD, min_distance
        
    except ImportError:
        logger.debug("imagehash not installed — skipping pHash filter")
        return True, 0
    except Exception as e:
        logger.debug(f"pHash error: {e}")
        return True, 0


# ── Match classification ──────────────────────────────────────────────────────

def classify_match(score: float, threshold_high: float = 0.90, threshold_medium: float = 0.80):
    if score >= threshold_high:   return "HIGH"
    if score >= threshold_medium: return "MEDIUM"
    return "LOW"


# ── Adaptive Entry Logic ─────────────────────────────────────────────────────

def should_process_video(metadata: dict, thumbnail_score: float) -> bool:
    title = metadata.get("title", "").lower()
    keyword_match = any(keyword in title for keyword in SUSPICIOUS_KEYWORDS)
    random_trigger = random.random() < FALLBACK_SAMPLE_RATE
    return keyword_match or random_trigger


# ── Funnel comparison ────────────────────────────────────────────────────────

def compare_input_to_candidates(
    source_embeddings: list,
    candidates: list,
    threshold_high: float = 0.90,
    threshold_medium: float = 0.80,
    thumbnail_clip_gate: float = 0.75,
    source_keyframes_list: list = None,
    media_dir: str = "media",
    cache: dict = None,
    model_name: str = "clip",
) -> list:
    """
    Adaptive 4-stage funnel. 
    Stage 1: Multi-keyframe pHash
    Stage 2: Thumbnail CLIP
    Stage 2.5: Fallback Sparse Frame
    Stage 3: Full Dense Frame Check
    """
    from processing.media_handler import get_frames_for_candidate
    from ai.embedding_generator import get_cached_or_generate
    
    if cache is None:
        cache = {}

    results = []
    
    for candidate in candidates:
        media_id = candidate.get("media_id", "?")
        title = candidate.get("title", "N/A")
        thumb_path = candidate.get("thumbnail_path")
        
        # Determine Stage 1
        pass_s1 = False
        s1_distance = -1
        if thumb_path and source_keyframes_list:
            pass_s1, s1_distance = phash_similarity(thumb_path, source_keyframes_list)
        elif not source_keyframes_list:
            pass_s1 = True # No source frames = passthrough

        # Determine Stage 2
        pass_s2 = False
        s2_score = 0.0
        thumb_embedding = candidate.get("thumbnail_embedding")
        if thumb_embedding:
            s2_score, _ = compute_max_similarity(source_embeddings, [thumb_embedding])
            pass_s2 = s2_score >= thumbnail_clip_gate
            
        stage_triggered = None
        proceed_to_s3 = False
        
        if pass_s1 and pass_s2:
            proceed_to_s3 = True
            stage_triggered = "Stage 2"
        else:
            # Check adaptive entry for Stage 2.5
            if should_process_video(candidate, s2_score):
                logger.info(f"  ↪️  Adaptive entry triggered for Fallback Stage 2.5: {title}")
                stage_triggered = "Stage 2.5"
                # Stage 2.5: Fallback Sparse Frame Sampling
                frames_2_5, _ = get_frames_for_candidate(
                    candidate, media_dir=media_dir,
                    fallback_sampling=True
                )
                if frames_2_5 and frames_2_5 != [thumb_path]:
                    fallback_embeddings = get_cached_or_generate(
                        f"{media_id}_fallback", frames_2_5, cache, model_name, 3
                    )
                    s2_5_score, _ = compute_max_similarity(source_embeddings, fallback_embeddings)
                    if s2_5_score > FALLBACK_THRESHOLD:
                        proceed_to_s3 = True

        if not proceed_to_s3:
            logger.debug(f"  ✂️  Killed in Funnel — skip {media_id}")
            continue
            
        stage_triggered = stage_triggered or "Stage 3"

        # ── Stage 3: Full video comparison ───────────────────────────
        full_embedding = candidate.get("embedding") # Full frame list
        if not full_embedding:
            logger.debug(f"  ⚠️  No full embedding for {media_id}")
            continue

        max_score, similarities = compute_max_similarity(source_embeddings, full_embedding)
        match_level = classify_match(max_score, threshold_high, threshold_medium)
        
        icon = "🚨" if match_level == "HIGH" else "⚠️ " if match_level == "MEDIUM" else "✅"
        logger.info(f"  {icon} Score={max_score:.4f} [{match_level}] {title}")
        
        if match_level in ("HIGH", "MEDIUM"):
            # Bug 5 FIX: Explainability Layer Enrichment
            strong_matches = sum(sim > 0.85 for sim in similarities)
            total_frames = len(full_embedding)
            match_ratio = strong_matches / total_frames if total_frames else 0.0
            
            results.append({
                "match_type": match_level,
                "score": max_score,
                "max_similarity": max_score,
                "matched_frames": strong_matches,
                "total_frames_checked": total_frames,
                "match_ratio": match_ratio,
                "strong_matches": strong_matches,
                "segment_detected": True,
                "stage_triggered": stage_triggered,
                "platform": candidate.get("platform"),
                "url": candidate.get("video_url") or candidate.get("url"),
                "title": title,
                "publish_date": candidate.get("publish_date", ""),
                "channel_name": candidate.get("channel_name", ""),
                "thumbnail_url": candidate.get("thumbnail_url", ""),
            })

    results.sort(key=lambda x: x["max_similarity"], reverse=True)
    return results