# AI Sports Piracy Detector

Detects unauthorized/pirated sports videos on YouTube and Instagram
by comparing a precomputed embedding vector against crawled content.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Check your environment
python setup.py

# 3. Set your API key in utils/config.py
#    YOUTUBE_API_KEY = "AIzaSy..."

# 4. Run (demo mode — no API key needed for embedding step)
python main.py --demo

# 5. Run with your real embedding
python main.py --embedding example_embedding.json
```

## All run commands

```bash
# Demo (random embedding — tests the pipeline)
python main.py --demo

# Your precomputed embedding from a JSON file
python main.py --embedding my_video_embedding.json

# Inline embedding vector
python main.py --vector "[0.12, -0.34, 0.56, ...]"

# YouTube only
python main.py --demo --platform youtube

# Instagram only
python main.py --demo --platform instagram

# Stricter threshold (fewer false positives)
python main.py --demo --threshold-high 0.92

# More sensitive (catch more matches)
python main.py --demo --threshold-high 0.85 --threshold-medium 0.75

# Generate HTML report after run
python main.py --demo --report

# Skip embedding cache (reprocess everything)
python main.py --demo --no-cache

# Custom output file
python main.py --demo --output my_results.json

# Use ResNet instead of CLIP (faster, less accurate)
python main.py --demo --model resnet
```

## Run tests

```bash
# All tests (no API key needed — everything is mocked)
pytest tests/ -v

# Single test file
pytest tests/test_similarity.py -v
pytest tests/test_youtube_crawler.py -v
pytest tests/test_instagram_crawler.py -v
pytest tests/test_embedding_generator.py -v
pytest tests/test_quota_tracker.py -v
pytest tests/test_report.py -v
pytest tests/test_pipeline.py -v
```

## Configuration (utils/config.py)

| Setting | Default | What it does |
|---|---|---|
| `YOUTUBE_API_KEY` | `"YOUR_KEY"` | YouTube Data API v3 key |
| `INSTAGRAM_ACCESS_TOKEN` | `None` | Instagram Graph API token |
| `THRESHOLD_HIGH` | `0.90` | Flag as piracy above this |
| `THRESHOLD_MEDIUM` | `0.80` | Flag for review above this |
| `PHASH_PREFILTER` | `0.60` | Stage-1 pHash gate |
| `THUMBNAIL_CLIP_GATE` | `0.75` | Stage-2 thumbnail CLIP gate |
| `MAX_QUOTA_PER_RUN` | `300` | YouTube API units cap per run |
| `EMBEDDING_MODEL` | `"clip"` | `"clip"` or `"resnet"` |

#cd .venv\Scripts
#.\Activate.ps1