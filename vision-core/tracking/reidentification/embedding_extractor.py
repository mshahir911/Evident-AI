"""
embedding_extractor.py

Modular visual appearance embedding extractor for Vision Core.
Extracts deep Re-ID feature embeddings from image crops using OSNet (via torchreid)
with an optional CLIP fallback mechanism.

Designed for reuse across both intra-video track stitching and cross-video re-identification.
"""

import logging
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    from .stitching_config import REID_BATCH_SIZE, REID_DEVICE, REID_MODEL_NAME
except (ImportError, ValueError):
    from stitching_config import REID_BATCH_SIZE, REID_DEVICE, REID_MODEL_NAME

logger = logging.getLogger(__name__)


class AppearanceEmbeddingExtractor:
    """
    Deep appearance embedding extractor wrapping OSNet Re-ID architectures
    with documented fallback to CLIP embeddings.
    """

    def __init__(
        self,
        model_name: str = REID_MODEL_NAME,
        device: Optional[str] = None,
        batch_size: int = REID_BATCH_SIZE,
        use_clip: bool = False,
    ) -> None:
        """
        Initialize the embedding extractor.

        Args:
            model_name: Name of the Re-ID model architecture (e.g. 'osnet_x1_0', 'osnet_x0_25', or CLIP 'ViT-B-32').
            device: Target execution device ('cuda', 'mps', 'cpu'). If None, defaults to REID_DEVICE.
            batch_size: Batch size for batched crop inference.
            use_clip: If True, initialize CLIP visual backbone instead of OSNet.
        """
        self.model_name = model_name
        self.device = device or REID_DEVICE
        self.batch_size = batch_size
        self.use_clip = use_clip
        self._extractor = None
        self._clip_model = None
        self._clip_preprocess = None

        self._init_model()

    def _init_model(self) -> None:
        """
        Instantiate the underlying neural network backbone.
        """
        if self.use_clip:
            self._init_clip()
        else:
            try:
                self._init_osnet()
            except Exception as e:
                logger.warning(
                    "Failed to initialize OSNet (%s). Falling back to CLIP if available: %s",
                    self.model_name,
                    e,
                )
                try:
                    self._init_clip()
                    self.use_clip = True
                except Exception as clip_err:
                    logger.error("Failed to initialize CLIP fallback: %s", clip_err)
                    raise RuntimeError(f"Could not initialize any Re-ID model: {e}") from clip_err

    def _init_osnet(self) -> None:
        """
        Initialize OSNet feature extractor via torchreid.
        """
        import torchreid

        logger.info(
            "Initializing OSNet FeatureExtractor (model: %s, device: %s) ...",
            self.model_name,
            self.device,
        )
        self._extractor = torchreid.utils.FeatureExtractor(
            model_name=self.model_name,
            device=self.device,
            verbose=False,
        )
        logger.info("OSNet FeatureExtractor initialized successfully.")

    def _init_clip(self) -> None:
        """
        Initialize CLIP feature extractor via open_clip.
        """
        import open_clip

        clip_model_name = self.model_name if "ViT" in self.model_name else "ViT-B-32"
        logger.info(
            "Initializing OpenCLIP FeatureExtractor (model: %s, device: %s) ...",
            clip_model_name,
            self.device,
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            clip_model_name,
            pretrained="laion2b_s34b_b79k",
            device=self.device,
        )
        model.eval()
        self._clip_model = model
        self._clip_preprocess = preprocess
        logger.info("OpenCLIP FeatureExtractor initialized successfully.")

    @staticmethod
    def crop_region(
        frame: np.ndarray,
        bbox: Union[Sequence[int], Sequence[float]],
    ) -> Optional[np.ndarray]:
        """
        Safely crop a bounding box region from a video frame with boundary clamping.

        Args:
            frame: Full video frame as a BGR numpy array.
            bbox: Bounding box coordinates [x1, y1, x2, y2].

        Returns:
            Optional[np.ndarray]: Cropped image region, or None if crop dimensions are invalid.
        """
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        x1 = max(0, int(round(bbox[0])))
        y1 = max(0, int(round(bbox[1])))
        x2 = min(w, int(round(bbox[2])))
        y2 = min(h, int(round(bbox[3])))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        return crop

    def extract_from_crop(self, crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract an L2-normalized 1D appearance feature embedding vector from a single crop.

        Args:
            crop: BGR numpy image array.

        Returns:
            Optional[np.ndarray]: 1D numpy array of float32 embeddings, or None if extraction fails.
        """
        if crop is None or crop.size == 0:
            return None

        embs = self.extract_batch([crop])
        if len(embs) > 0:
            return embs[0]
        return None

    def extract_from_frame(
        self,
        frame: np.ndarray,
        bbox: Union[Sequence[int], Sequence[float]],
    ) -> Optional[np.ndarray]:
        """
        Convenience method to crop a bounding box region from a frame and extract its embedding.

        Args:
            frame: Full video frame as a BGR numpy array.
            bbox: Bounding box coordinates [x1, y1, x2, y2].

        Returns:
            Optional[np.ndarray]: L2-normalized 1D embedding array.
        """
        crop = self.crop_region(frame, bbox)
        if crop is None:
            return None
        return self.extract_from_crop(crop)

    def extract_batch(
        self,
        crops: List[np.ndarray],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Extract L2-normalized feature embeddings for a list of image crops.

        Args:
            crops: List of BGR numpy image crops.
            batch_size: Optional override for inference batch size.

        Returns:
            np.ndarray: 2D numpy array of shape (N, D) where N = len(crops) and D is feature dimension.
        """
        if not crops:
            return np.empty((0, 512), dtype=np.float32)

        bs = batch_size or self.batch_size
        all_embeddings: List[torch.Tensor] = []

        if self.use_clip and self._clip_model is not None:
            from PIL import Image

            for i in range(0, len(crops), bs):
                batch_crops = crops[i : i + bs]
                pil_images = [
                    self._clip_preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                    for c in batch_crops
                ]
                tensor_batch = torch.stack(pil_images).to(self.device)
                with torch.no_grad():
                    feats = self._clip_model.encode_image(tensor_batch)
                    feats = F.normalize(feats, p=2, dim=1)
                    all_embeddings.append(feats.cpu())
        else:
            for i in range(0, len(crops), bs):
                batch_crops = crops[i : i + bs]
                with torch.no_grad():
                    feats = self._extractor(batch_crops)
                    if isinstance(feats, np.ndarray):
                        feats = torch.from_numpy(feats)
                    feats = F.normalize(feats, p=2, dim=-1)
                    all_embeddings.append(feats.cpu())

        if not all_embeddings:
            return np.empty((0, 512), dtype=np.float32)

        concatenated = torch.cat(all_embeddings, dim=0).numpy().astype(np.float32)
        return concatenated

    @staticmethod
    def compute_similarity(
        emb1: Union[np.ndarray, torch.Tensor],
        emb2: Union[np.ndarray, torch.Tensor],
    ) -> float:
        """
        Compute cosine similarity between two feature vectors.

        Args:
            emb1: First feature vector (1D or 2D).
            emb2: Second feature vector (1D or 2D).

        Returns:
            float: Cosine similarity score between -1.0 and 1.0.
        """
        if isinstance(emb1, np.ndarray):
            emb1 = torch.from_numpy(emb1).float()
        if isinstance(emb2, np.ndarray):
            emb2 = torch.from_numpy(emb2).float()

        if emb1.ndim == 1:
            emb1 = emb1.unsqueeze(0)
        if emb2.ndim == 1:
            emb2 = emb2.unsqueeze(0)

        emb1_norm = F.normalize(emb1, p=2, dim=-1)
        emb2_norm = F.normalize(emb2, p=2, dim=-1)

        sim = F.cosine_similarity(emb1_norm, emb2_norm, dim=-1)
        return float(sim.item())
