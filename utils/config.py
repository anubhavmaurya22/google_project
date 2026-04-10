# ============================================================
# utils/config.py — Central configuration
# ============================================================

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 🔑 API KEYS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YOUTUBE_API_KEY = "AIzaSyBvt4xjKbMrSOaaIO1tHhzEYQDQVLhEdi0"

# Instagram Graph API access token
# Token type : User access token (long-lived)
# Permissions: instagram_basic, pages_read_engagement
INSTAGRAM_ACCESS_TOKEN = "IGAAVfI8b6xaFBZAGFYeFlLQ05ZAUEFCX25BZAWxPTTVXVkJSaTRMa0l3NTBITlV2V2JRUDBqc0lXT1dUcVhwa196YllkazA2Q3pwOWs1ZA0wxdmtRYVBBbkROTjFCc2ptMjlaQlJMeTdndlByYkhGaEdhTHRDcGpfSkYwUU81TTRxcwZDZD"

# Instagram Business/Creator Account ID
# Find it: GET https://graph.facebook.com/me?fields=id,name&access_token=YOUR_TOKEN
# Or: Instagram app → Settings → Account → Professional account info
INSTAGRAM_USER_ID = "YOUR_INSTAGRAM_USER_ID_HERE"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 🔧 SIMILARITY THRESHOLDS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

THRESHOLD_HIGH      = 0.90   # likely piracy
THRESHOLD_MEDIUM    = 0.80   # worth reviewing
PHASH_PREFILTER     = 0.60   # Stage-1 perceptual hash gate
THUMBNAIL_CLIP_GATE = 0.75   # Stage-2 thumbnail CLIP gate

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 🔍 SEARCH QUERIES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YOUTUBE_QUERIES = [
    "sports highlights today",
    "match clips",
]
MAX_RESULTS_PER_QUERY = 50

INSTAGRAM_HASHTAGS  = ["football", "cricket", "highlights", "sportsvideo", "matchday"]
MAX_INSTAGRAM_POSTS = 10

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 📊 YOUTUBE QUOTA GUARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YOUTUBE_DAILY_QUOTA  = 10000
YOUTUBE_SEARCH_COST  = 100
YOUTUBE_DETAILS_COST = 1
MAX_QUOTA_PER_RUN    = 300

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ⚙️  PIPELINE SETTINGS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FRAME_INTERVAL_SECONDS = 2
MAX_FRAMES_PER_VIDEO   = 8
INPUT_KEYFRAMES        = 3
EMBEDDING_MODEL        = "clip"   # "clip" or "resnet"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 🔧 ANTI-EVASION & THRESHOLDS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SUSPICIOUS_KEYWORDS = ["full match", "highlights", "live", "free", "stream"]
FALLBACK_SAMPLE_RATE = 0.05
FALLBACK_THRESHOLD = 0.70
PHASH_THRESHOLD = 10  # threshold distance for phash
MAX_STAGE3_CALLS = 50

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 📁 PATHS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MATCHES_JSON     = "matches.json"
MEDIA_DIR        = "media"
THUMBNAILS_DIR   = "thumbnails"
EMBEDDING_CACHE  = "embedding_cache.json"
INPUT_FRAMES_DIR = "input_frames"
FAISS_INDEX_PATH = "faiss_index.bin"
FAISS_METADATA_PATH = "faiss_metadata.json"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 🌐 API ENDPOINTS (do not change)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEO_URL  = "https://www.googleapis.com/youtube/v3/videos"
GRAPH_API_VERSION  = "v18.0"
GRAPH_API_BASE     = f"https://graph.facebook.com/{GRAPH_API_VERSION}"