"""One image pair, registered views, optional iterative refinement, three readouts."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2
from .verification import SIZE, GRID, paired_object_evidence, proposals, outline, ordered

DEFAULT_QUERIES = (
    "water",
    "non-vegetated ground",
    "low vegetation",
    "trees",
    "building",
    "sports field",
)
DINO_WEIGHTS = "dinov3_vitl16_sat493m.safetensors"
SAM_WEIGHTS = "sam3.pt"


def vocabulary(queries):
    q = tuple(t.strip() for t in queries)
    if not 2 <= len(q) <= 16 or not all(q) or len(set(t.casefold() for t in q)) != len(q):
        raise ValueError(
            "Provide 2 to 16 distinct semantic classes, including competing classes."
        )
    return q


@dataclass(frozen=True)
class Prediction:
    """Date-specific accepted query bits and 1-based ordered labels. Zero means no change."""

    packed: np.ndarray
    labels: np.ndarray
    queries: tuple[str, ...]

    def mask(self, query=None):
        union = self.packed[0] | self.packed[1]
        return union != 0 if query is None else (union & (1 << self.queries.index(query))) != 0

    def describe(self):
        """A deterministic summary of the largest connected ordered event."""
        before, after = self.labels
        codes = before.astype(np.int32) * 32 + after
        largest = 0
        result = None
        for code in np.unique(codes[codes > 0]):
            _, _, stats, centers = cv2.connectedComponentsWithStats(
                (codes == code).astype(np.uint8), connectivity=8
            )
            k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area <= largest:
                continue
            x, y = centers[k]
            col = min(int(3 * x / codes.shape[1]), 2)
            row = min(int(3 * y / codes.shape[0]), 2)
            sector = (
                "upper left",
                "upper center",
                "upper right",
                "middle left",
                "center",
                "middle right",
                "lower left",
                "lower center",
                "lower right",
            )[3 * row + col]
            a, b = divmod(int(code), 32)
            largest = area
            result = {
                "from": self.queries[a - 1],
                "to": self.queries[b - 1],
                "sector": sector,
                "centroid_xy_normalized": [
                    float((x + 0.5) / codes.shape[1]),
                    float((y + 0.5) / codes.shape[0]),
                ],
                "text": f"The land cover in the {sector} changed from {self.queries[a-1]} to {self.queries[b-1]}.",
            }
        return result or {"text": "No verified change was detected."}


@dataclass
class Evidence:
    """Aligned inputs. Response axes are [view, date, class, y, x]."""

    votes: np.ndarray
    tokens: np.ndarray
    gate: np.ndarray
    queries: tuple[str, ...] = DEFAULT_QUERIES
    states: list | None = None

    def __post_init__(self):
        self.queries = vocabulary(self.queries)
        if self.votes.shape != (2, 2, len(self.queries), SIZE, SIZE) or self.tokens.shape != (
            2,
            GRID * GRID,
            1024,
        ):
            raise ValueError("Unexpected SAM response or DINO token dimensions")
        if self.gate.shape != (SIZE, SIZE) or self.gate.dtype != np.bool_:
            raise ValueError("Expected a boolean support mask at 256 x 256")
        if not (np.isfinite(self.votes).all() and np.isfinite(self.tokens).all()):
            raise ValueError("Non-finite evidence")

    def reversed(self):
        return Evidence(
            self.votes[:, ::-1],
            self.tokens[::-1],
            self.gate,
            self.queries,
            self.states[::-1] if self.states is not None else None,
        )

    def verify(self, *, cpv=True, shc=True, decoder=None, batch=12):
        """Omit decoder for the pre-IPR diagnostic. No reference labels enter this call."""
        if batch < 1:
            raise ValueError("Prompt batch size must be positive")
        votes = np.rint(np.clip(self.votes, 0, 1) * 255).astype(np.float32) / 255.0
        persistent, scores = paired_object_evidence(
            votes, self.tokens.astype(np.float32, copy=False)
        )
        jobs = proposals(persistent, scores, self.gate, cpv=cpv, shc=shc)
        masks = [[], []]
        for date, items in enumerate(jobs):
            if not items:
                continue
            if decoder is None:
                masks[date] = [item[2] for item in items]
            else:
                if self.states is None:
                    raise ValueError("IPR requires image states from encode()")
                decoded = decoder.refine_many(
                    self.states[date],
                    [(e, r, s) for _, e, r, s, _ in items],
                    np.ones_like(self.gate),
                    batch,
                    negative_seeds=[j[-1] for j in items],
                    source_state=self.states[1 - date],
                )
                masks[date] = [item[1] for item in decoded]
        packed = outline(jobs, masks, self.gate.shape)
        return Prediction(packed, ordered(packed, scores), self.queries)


class ChangeVerify:
    """Load local checkpoints once and reuse them across pairs."""

    def __init__(self, weights, *, rounds=3, low_memory=False):
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Image inference requires a CUDA GPU with BF16 support.")
        if rounds < 1:
            raise ValueError("IPR requires at least one round.")
        weights = Path(weights)
        for checkpoint in (DINO_WEIGHTS, SAM_WEIGHTS):
            if not (weights / checkpoint).is_file():
                raise FileNotFoundError(weights / checkpoint)
        from .models import DinoV3ChangeDetector, IterativeChangePrompter

        self.dino = DinoV3ChangeDetector(weights / DINO_WEIGHTS)
        self.low_memory = low_memory
        if low_memory:
            self.dino.model.cpu()
            torch.cuda.empty_cache()
        self.sam = IterativeChangePrompter(weights / SAM_WEIGHTS, confidence=0.4, rounds=rounds)

    def encode(self, before, after, queries=DEFAULT_QUERIES):
        """Encode two aligned 512 x 512 uint8 RGB arrays."""
        import torch
        from .models import dino_candidates, registered_sam

        q = vocabulary(queries)
        images = [before, after]
        for im in images:
            if im.shape != (512, 512, 3) or im.dtype != np.uint8:
                raise ValueError("Expected co-registered uint8 RGB tiles of size 512 x 512.")
        with torch.inference_mode():
            if self.low_memory:
                self.dino.model.cuda()
                try:
                    features, gate = dino_candidates(self.dino, images)
                finally:
                    self.dino.model.cpu()
                    torch.cuda.empty_cache()
                # Keep native SAM decoder states, but never batch the two image encodings.
                original = [registered_sam(self.sam, [im], phrases=q) for im in images]
                states = [item[0][0] for item in original]
                native = np.concatenate([item[1] for item in original])
                rotated = np.concatenate(
                    [
                        registered_sam(self.sam, [im], phrases=q, rotated=True)[1]
                        for im in images
                    ]
                )
            else:
                features, gate = dino_candidates(self.dino, images)
                states, native = registered_sam(self.sam, images, phrases=q)
                _, rotated = registered_sam(self.sam, images, phrases=q, rotated=True)
        return Evidence(np.stack([native, rotated]), features, gate, q, states)

    def predict(self, before, after, queries=DEFAULT_QUERIES, *, cpv=True, shc=True, ipr=True):
        return self.encode(before, after, queries).verify(
            cpv=cpv,
            shc=shc,
            decoder=self.sam if ipr else None,
            batch=1 if self.low_memory else 12,
        )
