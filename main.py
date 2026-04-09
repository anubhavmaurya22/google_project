#!/usr/bin/env python3
# ============================================================
# main.py — AI Sports Piracy Detector (v2 — funnel pipeline)
# ============================================================
#
# USAGE:
#   python main.py --demo                         # random embedding, no API
#   python main.py --embedding my_vec.json        # real embedding
#   python main.py --demo --platform youtube      # YouTube only
#   python main.py --demo --threshold-high 0.92  # stricter
#   python main.py --demo --no-cache              # skip cache
#
# ============================================================

import argparse
import json
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

from utils.config import (
    MATCHES_JSON, MEDIA_DIR, THUMBNAILS_DIR, EMBEDDING_CACHE,
    THRESHOLD_HIGH, THRESHOLD_MEDIUM, EMBEDDING_MODEL,
    FRAME_INTERVAL_SECONDS, MAX_FRAMES_PER_VIDEO, INPUT_KEYFRAMES,
    YOUTUBE_QUERIES, INSTAGRAM_HASHTAGS,
    MAX_RESULTS_PER_QUERY, MAX_INSTAGRAM_POSTS,
    PHASH_PREFILTER, THUMBNAIL_CLIP_GATE, INPUT_FRAMES_DIR,
)


def parse_args():
    p = argparse.ArgumentParser(description="AI Sports Piracy Detector v2")
    emb = p.add_mutually_exclusive_group(required=True)
    emb.add_argument("--embedding", "-e", type=str)
    emb.add_argument("--vector",    "-V", type=str)
    emb.add_argument("--demo",      action="store_true")
    p.add_argument("--platform", choices=["youtube", "instagram", "both"], default="both")
    p.add_argument("--threshold-high",        type=float, default=THRESHOLD_HIGH)
    p.add_argument("--threshold-medium",      type=float, default=THRESHOLD_MEDIUM)
    p.add_argument("--model", choices=["clip", "resnet"], default=EMBEDDING_MODEL)
    p.add_argument("--no-cache",  action="store_true")
    p.add_argument("--output", "-o", default=MATCHES_JSON)
    return p.parse_args()


def load_input_embedding(args) -> list:
    if args.demo:
        import random, math
        random.seed(42)
        vec = [random.gauss(0, 1) for _ in range(512)]
        mag = math.sqrt(sum(v*v for v in vec))
        logger.info("Demo mode: random 512-d embedding")
        return [v/mag for v in vec]
    if args.vector:
        return json.loads(args.vector)
    with open(args.embedding) as f:
        return json.load(f)


def run_funnel_pipeline(candidates, input_embedding, model_name,
                         cache, threshold_high, threshold_medium,
                         input_keyframe=None):
    """
    3-stage funnel: pHash → thumbnail CLIP → full video CLIP.
    Only candidates that pass each gate reach the next (expensive) stage.
    """
    from processing.media_handler  import get_frames_for_candidate
    from ai.embedding_generator    import get_cached_or_generate, generate_embedding
    from ai.similarity             import (
        phash_similarity, cosine_similarity,
        classify_match, compare_input_to_candidates,
    )

    enriched = []
    stats    = {"total": len(candidates), "s1_pass": 0, "s2_pass": 0, "s3_ready": 0}

    for i, cand in enumerate(candidates, 1):
        media_id = cand.get("media_id", f"unknown_{i}")
        title    = cand.get("title", "")[:50]
        logger.info(f"\n[{i}/{stats['total']}] {cand.get('platform')} — {title}")

        # ── Always download thumbnail first (free) ────────────────────────
        from processing.media_handler import download_thumbnail
        thumb_path = None
        if cand.get("thumbnail_url"):
            thumb_path = download_thumbnail(cand["thumbnail_url"], media_id, THUMBNAILS_DIR)
        cand["thumbnail_path"] = thumb_path

        # ── Stage 1: pHash pre-filter ─────────────────────────────────────
        if input_keyframe and thumb_path:
            ph = phash_similarity(input_keyframe, thumb_path)
            logger.info(f"  Stage 1 pHash: {ph:.3f}")
            if ph < PHASH_PREFILTER:
                logger.info(f"  ✂️  Killed by pHash gate ({ph:.3f} < {PHASH_PREFILTER})")
                continue
        stats["s1_pass"] += 1

        # ── Stage 2: Thumbnail CLIP similarity ───────────────────────────
        thumb_emb = None
        if thumb_path:
            thumb_emb = get_cached_or_generate(
                f"{media_id}_thumb", [thumb_path], cache, model_name, 1
            )
        cand["thumbnail_embedding"] = thumb_emb

        if thumb_emb and input_embedding:
            th_score = cosine_similarity(input_embedding, thumb_emb)
            logger.info(f"  Stage 2 thumbnail CLIP: {th_score:.3f}")
            if th_score < THUMBNAIL_CLIP_GATE:
                logger.info(f"  ✂️  Killed by thumbnail CLIP gate ({th_score:.3f} < {THUMBNAIL_CLIP_GATE})")
                continue
        stats["s2_pass"] += 1

        # ── Stage 3: Full video CLIP ──────────────────────────────────────
        frames, _ = get_frames_for_candidate(
            cand, media_dir=MEDIA_DIR, thumb_dir=THUMBNAILS_DIR,
            interval=FRAME_INTERVAL_SECONDS, max_frames=MAX_FRAMES_PER_VIDEO,
            skip_video=False,
        )

        full_emb = get_cached_or_generate(media_id, frames, cache, model_name, MAX_FRAMES_PER_VIDEO)
        if not full_emb:
            continue

        cand["embedding"] = full_emb
        enriched.append(cand)
        stats["s3_ready"] += 1

    logger.info(
        f"\n📊 Funnel: {stats['total']} → "
        f"S1 passed {stats['s1_pass']} → "
        f"S2 passed {stats['s2_pass']} → "
        f"S3 compared {stats['s3_ready']}"
    )

    return compare_input_to_candidates(
        input_embedding, enriched,
        threshold_high, threshold_medium,
        phash_gate=PHASH_PREFILTER,
        thumbnail_clip_gate=THUMBNAIL_CLIP_GATE,
        input_keyframe=input_keyframe,
    )


def print_dashboard(matches, elapsed, platform, candidates_total):
    high   = [m for m in matches if m["match_level"] == "High"]
    medium = [m for m in matches if m["match_level"] == "Medium"]
    print("\n" + "=" * 65)
    print("  AI SPORTS PIRACY DETECTOR — RESULTS")
    print("=" * 65)
    print(f"  Platforms checked : {platform.upper()}")
    print(f"  Candidates total  : {candidates_total}")
    print(f"  Time elapsed      : {elapsed:.1f}s")
    print(f"  High (piracy)     : {len(high)}")
    print(f"  Medium (review)   : {len(medium)}")
    print("=" * 65)
    if not matches:
        print("  No matches above threshold.\n")
        return
    for i, m in enumerate(matches, 1):
        tag = "PIRACY" if m["match_level"] == "High" else "REVIEW"
        print(f"\n  [{tag}] #{i}  Score={m['score']:.4f}  {m['platform']}")
        print(f"    {m.get('title','')[:60]}")
        print(f"    {m.get('url','N/A')}")
    print("\n" + "=" * 65 + "\n")


def main():
    args = parse_args()
    t0   = time.time()

    input_embedding = load_input_embedding(args)

    from ai.embedding_generator import load_cache, save_cache
    cache = {} if args.no_cache else load_cache(EMBEDDING_CACHE)

    # Find/create one input keyframe for Stage-1 pHash
    input_keyframe = None
    kf_path = os.path.join(INPUT_FRAMES_DIR, "keyframe_0_0.0s.jpg")
    if os.path.exists(kf_path):
        input_keyframe = kf_path
        logger.info(f"Using existing keyframe: {kf_path}")

    candidates = []
    if args.platform in ("youtube", "both"):
        from crawler.youtube_crawler import fetch_youtube_candidates
        candidates.extend(fetch_youtube_candidates(YOUTUBE_QUERIES, MAX_RESULTS_PER_QUERY))

    if args.platform in ("instagram", "both"):
        from crawler.instagram_crawler import fetch_instagram_candidates
        candidates.extend(fetch_instagram_candidates(INSTAGRAM_HASHTAGS, MAX_INSTAGRAM_POSTS))

    if not candidates:
        logger.error("No candidates found. Check API keys in utils/config.py")
        sys.exit(1)

    logger.info(f"\n📦 {len(candidates)} total candidates — starting funnel pipeline\n")

    matches = run_funnel_pipeline(
        candidates, input_embedding, args.model, cache,
        args.threshold_high, args.threshold_medium,
        input_keyframe=input_keyframe,
    )

    if not args.no_cache:
        save_cache(cache, EMBEDDING_CACHE)

    output = {
        "input_embedding_dims": len(input_embedding),
        "candidates_checked":   len(candidates),
        "matches_found":        len(matches),
        "threshold_high":       args.threshold_high,
        "threshold_medium":     args.threshold_medium,
        "matches":              matches,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print_dashboard(matches, time.time() - t0, args.platform, len(candidates))


if __name__ == "__main__":
    main()


# ── Report generation hook (called from main after run) ───────────────────────

def maybe_generate_report(output_json: str, generate: bool = False):
    """
    Optionally generate an HTML report after a run.
    Call with --report flag or set generate=True.
    """
    if not generate:
        return
    try:
        from utils.report import generate_html_report
        html = generate_html_report(output_json, output_json.replace(".json", ".html"))
        if html:
            print(f"  📊 HTML report: {html}")
    except Exception as e:
        logger.warning(f"Report generation failed: {e}")