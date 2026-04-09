# ============================================================
# setup.py — Quick environment check & setup helper
# ============================================================
# Run this first to verify your environment is ready:
#   python setup.py
# ============================================================

import sys
import os
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

REQUIRED = [
    ("requests",      "requests"),
    ("PIL",           "Pillow"),
    ("cv2",           "opencv-python"),
    ("yt_dlp",        "yt-dlp"),
    ("imagehash",     "imagehash"),
    ("numpy",         "numpy"),
]

OPTIONAL = [
    ("torch",         "torch torchvision open-clip-torch", "needed for CLIP/ResNet embedding"),
    ("playwright",    "playwright",                         "needed for Instagram scraping"),
]

def check(label, module):
    try:
        __import__(module.replace("-", "_").split()[0])
        print(f"  OK   {label}")
        return True
    except ImportError:
        print(f"  MISS {label}  →  pip install {module}")
        return False

def check_api_key():
    try:
        from utils.config import YOUTUBE_API_KEY, INSTAGRAM_ACCESS_TOKEN
        if YOUTUBE_API_KEY == "YOUR_YOUTUBE_API_KEY_HERE":
            print("  WARN YouTube API key not set in utils/config.py")
        else:
            print(f"  OK   YouTube API key set ({YOUTUBE_API_KEY[:8]}...)")
        if INSTAGRAM_ACCESS_TOKEN:
            print("  OK   Instagram access token set")
        else:
            print("  INFO Instagram token not set (simulation/Playwright will be used)")
    except Exception as e:
        print(f"  ERR  Could not read config: {e}")

print("\n=== Piracy Detector — Environment Check ===\n")
print("Required packages:")
all_ok = all(check(label, mod) for label, mod in REQUIRED)

print("\nOptional packages:")
for label, mod, note in OPTIONAL:
    try:
        __import__(label)
        print(f"  OK   {label}  ({note})")
    except ImportError:
        print(f"  SKIP {label}  ({note})")
        print(f"       Install: pip install {mod}")

print("\nAPI keys (utils/config.py):")
check_api_key()

print("\nPython version:", sys.version.split()[0])
print("Project root  :", ROOT)

if all_ok:
    print("\nReady to run:")
    print("  python main.py --demo                        # test run (no API key needed)")
    print("  python main.py --embedding example_embedding.json  # use example embedding")
    print("  python main.py --demo --platform youtube     # YouTube only")
else:
    print("\nInstall missing packages first:")
    print("  pip install -r requirements.txt")

print()
