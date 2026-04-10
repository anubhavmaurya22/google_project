#!/usr/bin/env python3
# ============================================================
# main.py — AI Sports Piracy Detector (v3 — Anti-Evasion Funnel)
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
    FRAME_INTERVAL_SECONDS, MAX_FRAMES_PER_VIDEO,
    YOUTUBE_QUERIES, INSTAGRAM_HASHTAGS,
    MAX_RESULTS_PER_QUERY, MAX_INSTAGRAM_POSTS,
    THUMBNAIL_CLIP_GATE, INPUT_FRAMES_DIR,
    FAISS_INDEX_PATH, FAISS_METADATA_PATH
)
from ai.embedding_generator import (
    generate_embedding_for_frames,
    init_faiss_index,
    add_to_faiss,
    search_faiss
)


def parse_args():
    p = argparse.ArgumentParser(description="AI Sports Piracy Detector v3")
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
        data = json.loads(args.vector)
    else:
        with open(args.embedding) as f:
            data = json.load(f)
    
    return data


def run_funnel_pipeline(candidates, source_embeddings, source_keyframes_list, model_name,
                         cache, threshold_high, threshold_medium,
                         faiss_index=None, faiss_metadata=None):
    from ai.similarity import compare_input_to_candidates
    return compare_input_to_candidates(
        source_embeddings=source_embeddings,
        candidates=candidates,
        threshold_high=threshold_high,
        threshold_medium=threshold_medium,
        thumbnail_clip_gate=THUMBNAIL_CLIP_GATE,
        source_keyframes_list=source_keyframes_list,
        media_dir=MEDIA_DIR,
        cache=cache,
        model_name=model_name
    )


def print_dashboard(matches, elapsed, platform, candidates_total):
    high   = [m for m in matches if m["match_type"] == "HIGH"]
    medium = [m for m in matches if m["match_type"] == "MEDIUM"]
    print("\n" + "=" * 65)
    print("  AI SPORTS PIRACY DETECTOR — RESULTS")
    print("=" * 65)
    print(f"  Platforms checked  : {platform.upper()}")
    print(f"  Candidates total   : {candidates_total}")
    print(f"  Time elapsed       : {elapsed:.1f}s")
    print(f"  HIGH Matches       : {len(high)}")
    print(f"  MEDIUM Matches     : {len(medium)}")
    print("=" * 65)
    if not matches:
        print("  No matches above threshold.\n")
        return
    for i, m in enumerate(matches, 1):
        tag = m["match_type"]
        print(f"\n  [{tag}] #{i}  Score={m['max_similarity']:.4f} ({m['stage_triggered']})  {m['platform']}")
        print(f"    {m.get('title','')[:60]}")
        print(f"    {m.get('url','N/A')}")
        print(f"    Explanation: Detected in {m['matched_frames']}/{m['total_frames_checked']} frames")
    print("\n" + "=" * 65 + "\n")


def main():
    args = parse_args()
    t0   = time.time()

    # Load fallback dummy inputs just in case
    raw_embedding = load_input_embedding(args)

    from ai.embedding_generator import load_cache, save_cache
    cache = {} if args.no_cache else load_cache(EMBEDDING_CACHE)

    source_keyframes_list = []
    if os.path.exists(INPUT_FRAMES_DIR):
        source_keyframes_list = sorted([
            os.path.join(INPUT_FRAMES_DIR, f) 
            for f in os.listdir(INPUT_FRAMES_DIR) 
            if f.endswith((".jpg", ".png"))
        ])

    source_embeddings = []
    if source_keyframes_list:
        logger.info(f"Generating source embeddings from {len(source_keyframes_list)} frames.")
        source_embeddings = generate_embedding_for_frames(
            source_keyframes_list, args.model, max_frames=len(source_keyframes_list)
        )
    
    if not source_embeddings:
        logger.warning("No source frames available to generate source_embeddings. Falling back to CLI argument.")
        if raw_embedding and isinstance(raw_embedding[0], float):
            source_embeddings = [raw_embedding]
        else:
            source_embeddings = raw_embedding
            
    if not source_embeddings:
        logger.error("Could not determine source_embeddings.")
        sys.exit(1)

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

    logger.info(f"\n📦 {len(candidates)} total candidates — starting adaptive funnel pipeline\n")

    # Initialize FAISS scalable storage index 
    embed_dim = len(source_embeddings[0])
    faiss_index = init_faiss_index(embed_dim)
    faiss_metadata = {}
    
    if os.path.exists(FAISS_METADATA_PATH):
        try:
            with open(FAISS_METADATA_PATH, "r") as f:
                faiss_metadata = json.load(f)
        except Exception:
            pass

    matches = run_funnel_pipeline(
        candidates, source_embeddings, source_keyframes_list, args.model, cache,
        args.threshold_high, args.threshold_medium, faiss_index, faiss_metadata
    )

    # After pipeline, add the generated embeddings of matches to FAISS purely for retrieval
    if faiss_index is not None:
        for m in matches:
            # Reconstruct candidate and add to FAISS
            candidate_dict = next((c for c in candidates if c.get("media_id") == m.get("media_id")), None)
            if candidate_dict and "embedding" in candidate_dict:
                add_to_faiss(faiss_index, faiss_metadata, m.get("media_id", ""), candidate_dict["embedding"])
                
        import faiss
        faiss.write_index(faiss_index, FAISS_INDEX_PATH)
        with open(FAISS_METADATA_PATH, "w") as f:
            json.dump(faiss_metadata, f)

    if not args.no_cache:
        save_cache(cache, EMBEDDING_CACHE)

    output = {
        "input_embedding_dims": embed_dim,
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