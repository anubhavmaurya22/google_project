# ============================================================
# ai/embedding_generator.py — Generate embeddings from images
# ============================================================
# Uses CLIP (default) or ResNet18 to convert a frame/image
# into a float vector that can be compared with cosine similarity.
#
# 🔧 YOUR CHANGES: set EMBEDDING_MODEL in utils/config.py
#    "clip"   → more accurate, needs: pip install torch torchvision open-clip-torch
#    "resnet" → faster/lighter, needs: pip install torch torchvision
# ============================================================

import os
import json
import logging

logger = logging.getLogger(__name__)

# ── Model singletons (loaded once, reused) ────────────────────────────────────
_clip_model     = None
_clip_preprocess = None
_clip_device    = None
_resnet_model   = None
_resnet_transform = None


def _load_clip():
    global _clip_model, _clip_preprocess, _clip_device
    if _clip_model is not None:
        return _clip_model, _clip_preprocess, _clip_device
    try:
        import torch
        import open_clip
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model = model.to(device).eval()
        _clip_model, _clip_preprocess, _clip_device = model, preprocess, device
        logger.info(f"✅ CLIP model loaded on {device}")
        return model, preprocess, device
    except ImportError:
        logger.error("❌ CLIP not installed. Run: pip install open-clip-torch torch torchvision")
        return None, None, None


def _load_resnet():
    global _resnet_model, _resnet_transform
    if _resnet_model is not None:
        return _resnet_model, _resnet_transform
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Identity()   # remove classification head → 512-d vector
        model = model.to(device).eval()
        transform = T.Compose([
            T.Resize(256), T.CenterCrop(224), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _resnet_model, _resnet_transform = (model, device), transform
        logger.info(f"✅ ResNet18 model loaded on {device}")
        return (model, device), transform
    except ImportError:
        logger.error("❌ PyTorch not installed. Run: pip install torch torchvision")
        return None, None


def generate_embedding(image_path: str, model_name: str = "clip") -> list:
    """
    Generate a normalized embedding vector from a single image file.

    Args:
        image_path:  Path to a JPEG/PNG image (frame or thumbnail).
        model_name:  "clip" (default, more accurate) or "resnet" (faster).

    Returns:
        List of floats (embedding vector), or [] on failure.
    """
    if not os.path.exists(image_path):
        logger.warning(f"⚠️  Image not found: {image_path}")
        return []

    try:
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        logger.error(f"❌ Cannot open image {image_path}: {e}")
        return []

    try:
        import torch
    except ImportError:
        logger.error("❌ PyTorch not installed. Run: pip install torch")
        return []

    if model_name == "clip":
        model, preprocess, device = _load_clip()
        if model is None:
            return []
        with torch.no_grad():
            tensor = preprocess(img).unsqueeze(0).to(device)
            vec = model.encode_image(tensor).squeeze().cpu().tolist()

    elif model_name == "resnet":
        (model, device), transform = _load_resnet()
        if model is None:
            return []
        with torch.no_grad():
            tensor = transform(img).unsqueeze(0).to(device)
            vec = model(tensor).squeeze().cpu().tolist()

    else:
        logger.error(f"❌ Unknown model: {model_name}. Use 'clip' or 'resnet'.")
        return []

    # L2-normalize so cosine similarity = dot product
    mag = sum(v * v for v in vec) ** 0.5
    return [v / mag for v in vec] if mag > 0 else vec


def generate_embedding_for_frames(frame_paths: list,
                                   model_name: str = "clip",
                                   max_frames: int = 8) -> list:
    """
    Generate embeddings for multiple frames and return their AVERAGE vector.
    Averaging gives a single representative embedding for the whole video clip.

    Args:
        frame_paths: List of frame image paths.
        model_name:  "clip" or "resnet".
        max_frames:  Cap how many frames to process (speed optimisation).

    Returns:
        Single averaged embedding vector (list of floats), or [].
    """
    # Sample evenly if too many frames
    if len(frame_paths) > max_frames:
        step = len(frame_paths) // max_frames
        frame_paths = frame_paths[::step][:max_frames]

    vectors = []
    for path in frame_paths:
        vec = generate_embedding(path, model_name)
        if vec:
            vectors.append(vec)

    if not vectors:
        return []

    # Average all frame embeddings
    n   = len(vectors)
    dim = len(vectors[0])
    avg = [sum(vectors[i][d] for i in range(n)) / n for d in range(dim)]

    # Re-normalize
    mag = sum(v * v for v in avg) ** 0.5
    return [v / mag for v in avg] if mag > 0 else avg


# ── Embedding cache (avoid reprocessing same media) ───────────────────────────

def load_cache(cache_path: str) -> dict:
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, cache_path: str):
    with open(cache_path, "w") as f:
        json.dump(cache, f)


def get_cached_or_generate(media_id: str,
                             frame_paths: list,
                             cache: dict,
                             model_name: str = "clip",
                             max_frames: int = 8) -> list:
    """
    Return cached embedding if available, otherwise generate and cache it.

    Args:
        media_id:    Unique ID for this video/post (used as cache key).
        frame_paths: Frames to embed if not cached.
        cache:       The in-memory cache dict (load with load_cache()).
        model_name:  "clip" or "resnet".
        max_frames:  Cap on frames processed.

    Returns:
        Embedding vector (list of floats).
    """
    if media_id in cache:
        logger.debug(f"  💾 Cache hit: {media_id}")
        return cache[media_id]

    vec = generate_embedding_for_frames(frame_paths, model_name, max_frames)
    if vec:
        cache[media_id] = vec
    return vec