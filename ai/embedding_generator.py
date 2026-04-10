# ============================================================
# ai/embedding_generator.py — Generate embeddings from images
# ============================================================

import os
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
        logger.error("❌ PyTorch not installed")
        return []

    if model_name == "clip":
        model, preprocess, device = _load_clip()
        if model is None: return []
        with torch.no_grad():
            tensor = preprocess(img).unsqueeze(0).to(device)
            vec = model.encode_image(tensor).squeeze().cpu().tolist()
    elif model_name == "resnet":
        (model, device), transform = _load_resnet()
        if model is None: return []
        with torch.no_grad():
            tensor = transform(img).unsqueeze(0).to(device)
            vec = model(tensor).squeeze().cpu().tolist()
    else:
        logger.error(f"❌ Unknown model: {model_name}")
        return []

    # L2-normalize
    mag = sum(v * v for v in vec) ** 0.5
    return [v / mag for v in vec] if mag > 0 else vec


def generate_embedding_for_frames(frame_paths: list,
                                   model_name: str = "clip",
                                   max_frames: int = 8) -> list:
    """
    Generate embeddings for multiple frames and return them as a LIST.
    (Removed embedding averaging per specifications to support robust detection)
    """
    if len(frame_paths) > max_frames:
        step = len(frame_paths) // max_frames
        frame_paths = frame_paths[::step][:max_frames]

    vectors = []
    for path in frame_paths:
        vec = generate_embedding(path, model_name)
        if vec:
            vectors.append(vec)

    return vectors


# ── FAISS INTEGRATION (Storage / Scalable Retrieval) ───────────────────────

def init_faiss_index(dim: int):
    """Initialize FAISS index for high-scale retrieval (InnerProduct for normalized vectors = cosine sim)."""
    try:
        import faiss
    except ImportError:
        logger.warning("FAISS not installed, running mock FAISS. Install: pip install faiss-cpu")
        return None
    
    index = faiss.IndexFlatIP(dim)
    return index

def add_to_faiss(index, metadata_store: dict, media_id: str, embeddings: list):
    """Add multi-frame embeddings to FAISS."""
    if not index or not embeddings:
        return
    import faiss
    import numpy as np
    
    vecs = np.array(embeddings, dtype=np.float32)
    start_id = len(metadata_store)
    for i in range(len(vecs)):
        metadata_store[start_id + i] = media_id
    index.add(vecs)

def search_faiss(index, query_vector: list, k: int = 5):
    """Search FAISS index with a single query vector."""
    if not index:
        return None, None
    import faiss
    import numpy as np
    q = np.array([query_vector], dtype=np.float32)
    D, I = index.search(q, k)
    return D, I


# ── Compatibility Caching (for funnel) ───────────────────────────

def get_cached_or_generate(media_id: str,
                             frame_paths: list,
                             cache: dict,
                             model_name: str = "clip",
                             max_frames: int = 8) -> list:
    if media_id in cache:
        logger.debug(f"  💾 Cache hit: {media_id}")
        return cache[media_id]

    # Returns LIST of embeddings
    vecs = generate_embedding_for_frames(frame_paths, model_name, max_frames)
    if vecs:
        cache[media_id] = vecs
    return vecs