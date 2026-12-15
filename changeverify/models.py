"""Frozen feature extraction, SAM 3 semantic probing and iterative point prompting."""

from collections import defaultdict
from dataclasses import replace
from itertools import batched

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .verification import strongest, CUTOFF, SIZE as SIDE

NUM_BINS = 4096
SAT_MODEL = "vit_large_patch16_dinov3.sat493m"


class DinoV3ChangeDetector:
    """Aligned patch cosine distance, interpolated onto the original image grid."""

    def __init__(self, checkpoint, size=512, model=SAT_MODEL):
        import timm
        from safetensors.torch import load_file

        if size < 16 or size % 16:
            raise ValueError("DINOv3 patch size is 16; the input size must be divisible by 16")
        self.model = timm.create_model(model, pretrained=False, img_size=size, num_classes=0)
        self.model.load_state_dict(load_file(str(checkpoint)), strict=True)
        self.model = self.model.eval().requires_grad_(False).cuda()
        self.size = size
        self.grid_size = size // 16
        self.mean = torch.tensor(self.model.pretrained_cfg["mean"], device="cuda")[
            None, :, None, None
        ]
        self.std = torch.tensor(self.model.pretrained_cfg["std"], device="cuda")[
            None, :, None, None
        ]

    @torch.inference_mode()
    def aligned_features(self, before, after):
        if before.shape != after.shape or before.ndim != 3 or before.shape[-1] != 3:
            raise ValueError("DINOv3 expects aligned H×W×3 RGB arrays")
        height, width = before.shape[:2]
        scale = self.size / max(height, width)
        resized = (max(1, round(height * scale)), max(1, round(width * scale)))
        pixels = (
            torch.from_numpy(np.stack([before, after])).cuda().permute(0, 3, 1, 2).float() / 255
        )
        pixels = F.interpolate(
            pixels, size=resized, mode="bilinear", align_corners=False, antialias=True
        )
        pixels = F.pad(
            pixels,
            (0, self.size - resized[1], 0, self.size - resized[0]),
            mode="replicate",
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = self.model.forward_features((pixels - self.mean) / self.std)
        return tokens[:, self.model.num_prefix_tokens :].float(), resized


def score_bins(distance):
    return np.minimum((distance * (NUM_BINS / 2)).astype(np.int32), NUM_BINS - 1)


def candidate_cutoff(distance):
    """Return the first score bin entirely at or above a cosine distance."""
    return min(NUM_BINS - 1, int(np.ceil(distance * NUM_BINS / 2)))


def dino_candidates(model, images):
    tokens, resized = model.aligned_features(*images)
    if resized != (512, 512) or tokens.shape != (2, 1024, 1024):
        raise ValueError("The profile expects original 512×512 SECOND RGB pairs")
    distance = 1.0 - F.cosine_similarity(*tokens, dim=-1)
    full = F.interpolate(
        distance.view(1, 1, 32, 32), resized, mode="bilinear", align_corners=False
    )
    native_gate = score_bins(full[0, 0].clamp(0, 2).cpu().numpy()) >= candidate_cutoff(CUTOFF)
    gate = (
        cv2.resize(native_gate.astype(np.uint8), (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
        > 0
    )
    return tokens.half().float().cpu().numpy(), gate


def pick_batch(obj, index, count):
    if isinstance(obj, torch.Tensor):
        return obj[index : index + 1] if obj.ndim and obj.shape[0] == count else obj
    if isinstance(obj, dict):
        return {k: pick_batch(v, index, count) for k, v in obj.items()}
    if isinstance(obj, list):
        return [pick_batch(v, index, count) for v in obj]
    if isinstance(obj, tuple):
        return tuple(pick_batch(v, index, count) for v in obj)
    return obj


class Sam3Semantics:
    def __init__(self, checkpoint, threshold=0.4, *, interactive=False):
        import torch

        precision = torch.get_float32_matmul_precision()
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            model = build_sam3_image_model(
                checkpoint_path=str(checkpoint),
                load_from_HF=False,
                device="cuda",
                enable_inst_interactivity=interactive,
            )
            model.eval().requires_grad_(False)
            self.processor = Sam3Processor(model, confidence_threshold=threshold)
        finally:
            # The SAM3 builder changes process-wide TF32 settings on import.
            # Keep the class-agnostic control identical in the combined run.
            torch.set_float32_matmul_precision(precision)
            torch.backends.cudnn.allow_tf32 = cudnn_tf32


class IterativeChangePrompter:
    """Use a feature-derived initial logit and correct missed or excess area."""

    def __init__(
        self, checkpoint, confidence=0.4, rounds=3, *, use_features=True, interactive=True
    ):
        self.processor = Sam3Semantics(
            checkpoint, confidence, interactive=interactive
        ).processor
        self.confidence = confidence
        self.rounds = rounds
        self.use_features = use_features
        self.text = {}

    @torch.inference_mode()
    def feature_prompt(self, state, seed, background):
        """Project the selected visual token back onto the image in its own embedding space."""
        if "unit_visual" not in state:
            state["unit_visual"] = F.normalize(
                state["backbone_out"]["vision_features"][0].float(), dim=0
            )
        visual = state["unit_visual"]
        height, width = visual.shape[-2:]
        x = min(width - 1, int((seed[0] + 0.5) * width / state["original_width"]))
        y = min(height - 1, int((seed[1] + 0.5) * height / state["original_height"]))
        similarity = (visual * visual[:, y, x, None, None]).sum(0)
        bg = torch.from_numpy(background.astype(np.float32)).to(visual.device)[None, None]
        bg = F.interpolate(bg, size=(height, width), mode="area")[0, 0] > 0.5
        reference = similarity[bg].median() if bg.any() else similarity.median()
        # Use query-irrelevant regions as the low end and the exemplar as the high end.
        response = ((similarity - reference) / (1 - reference).clamp_min(1e-4)).clamp(0, 1)
        size = (
            self.processor.model.inst_interactive_predictor.model.sam_prompt_encoder.mask_input_size
        )
        return (
            F.interpolate(
                (8 * response - 4)[None, None],
                size=size,
                mode="bilinear",
                align_corners=False,
            )[0]
            .cpu()
            .numpy()
        )

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def refine_many(
        self,
        state,
        proposals,
        valid,
        batch_size=12,
        *,
        negative_seeds=None,
        source_state=None,
        shape_prior=None,
        mask_validators=None,
    ):
        # Batch requests with matching geometry while preserving per-instance stopping.
        if negative_seeds is None:
            negative_seeds = [None] * len(proposals)
        if mask_validators is None:
            mask_validators = [None] * len(proposals)
        steps = [
            self._refinement_steps(
                state,
                evidence,
                region,
                seed,
                valid,
                source_state,
                negative,
                shape_prior,
                validator,
            )
            for (evidence, region, seed), negative, validator in zip(
                proposals, negative_seeds, mask_validators, strict=True
            )
        ]
        requests = {i: next(step) for i, step in enumerate(steps)}
        results = [None] * len(steps)
        while requests:
            groups = defaultdict(list)
            for i, request in requests.items():
                key = (
                    len(request["point_labels"]),
                    request["mask_input"] is None,
                    request["multimask_output"],
                )
                groups[key].append(i)
            following = {}
            for (_, no_mask, multi), indices in groups.items():
                for group in batched(indices, batch_size):
                    if len(group) == 1:
                        received = [
                            self.processor.model.predict_inst(state, **requests[group[0]])
                        ]
                    else:
                        prompts = [requests[i] for i in group]
                        point_coords = np.stack([r["point_coords"] for r in prompts])
                        point_labels = np.stack([r["point_labels"] for r in prompts])
                        mask_input = (
                            None if no_mask else np.stack([r["mask_input"] for r in prompts])
                        )
                        outputs = self.processor.model.predict_inst(
                            state,
                            point_coords=point_coords,
                            point_labels=point_labels,
                            mask_input=mask_input,
                            multimask_output=multi,
                        )
                        received = zip(*outputs, strict=True)
                    for i, prediction in zip(group, received, strict=True):
                        try:
                            following[i] = steps[i].send(prediction)
                        except StopIteration as result:
                            results[i] = result.value
            requests = following
        return results

    def _refinement_steps(
        self,
        state,
        evidence,
        region,
        seed,
        valid,
        source_state,
        negative_seed,
        shape_prior=None,
        mask_validator=None,
    ):
        points, labels = [seed], [1]
        if negative_seed is not None:
            points.append(negative_seed)
            labels.append(0)
        previous_logits = None
        if self.use_features:
            background = valid & ~region & (evidence <= 0)
            previous_logits = self.feature_prompt(state, seed, background)
            if source_state is not None:
                previous_logits = (
                    previous_logits + self.feature_prompt(source_state, seed, background)
                ) / 2
        best_mask = np.zeros(region.shape, dtype=bool)
        first_mask = best_mask
        best_fit = 0.0
        # Evaluate prompt consistency against the entire local text response, including pixels outside DINO.
        target = np.where(region, np.maximum(evidence, 0), 0)
        mass = float(target.sum())
        for iteration in range(self.rounds):
            masks, qualities, logits = yield {
                "point_coords": np.asarray(points, np.float32),
                "point_labels": np.asarray(labels, np.int32),
                "mask_input": previous_logits,
                "multimask_output": iteration == 0,
            }
            improved = False
            rejected_shape = False
            for mask, quality, low_res in zip(masks, qualities, logits):
                # Preserve the instance containing the originating prompt and honour raster NoData.
                connected = ((mask > 0) & valid).astype("uint8")
                if not connected[seed[1], seed[0]]:
                    continue
                cv2.floodFill(connected, None, seed, 2, flags=8)
                proposal = connected == 2
                if any(
                    bool(proposal[y, x]) != bool(label) for (x, y), label in zip(points, labels)
                ):
                    continue
                if mask_validator is not None and not mask_validator(proposal):
                    rejected_shape = True
                    continue
                fit = (
                    float(quality)
                    * 2
                    * target[proposal].sum(dtype=np.float64)
                    / (proposal.sum() + mass)
                )
                if shape_prior is not None:
                    fit *= shape_prior(proposal)
                if fit > best_fit:
                    best_fit = fit
                    best_mask = proposal
                    previous_logits = low_res[None]
                    improved = True
            if iteration == 0:
                first_mask = best_mask
            if iteration + 1 == self.rounds:
                break
            if not improved:
                if rejected_shape and mask_validator is not None and not best_mask.any():
                    strong = (evidence >= self.confidence) & region & valid
                    depth = cv2.distanceTransform(
                        np.pad(strong.astype(np.uint8), 1),
                        cv2.DIST_L2,
                        cv2.DIST_MASK_PRECISE,
                    )[1:-1, 1:-1]
                    eligible = depth > 1.0
                    for px, py in points:
                        eligible[py, px] = False
                    correction = strongest(depth * evidence, eligible)
                    if correction is not None:
                        points.append(correction)
                        labels.append(1)
                        continue
                break
            leftover = region & ~best_mask & (evidence >= self.confidence)
            overreach = best_mask & (evidence <= 0)
            if not leftover.any() and not overreach.any():
                break
            # Correct the larger residual, choosing a point inside a coherent error region.
            positive = leftover.sum() >= overreach.sum()
            eligible = (leftover if positive else overreach).copy()
            for x, y in points:
                eligible[y, x] = False
            depth = cv2.distanceTransform(eligible.astype("uint8"), cv2.DIST_L2, 3)
            weight = np.clip(evidence if positive else 1 - evidence, 0, 2)
            correction = strongest(depth * weight, eligible)
            if correction is None:
                break
            points.append(correction)
            labels.append(int(positive))
        return first_mask, best_mask, points, labels


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def ground_batch(model, images, *, phrases, side=SIDE, confidence=0.2, return_states=True):
    """Keep the text-conditioned dense head as evidence for missed instance queries."""
    proc = model.processor
    states = proc.set_image_batch([Image.fromarray(img) for img in images])
    back = states["backbone_out"]
    if phrases not in model.text:
        model.text[phrases] = proc.model.backbone.forward_text(
            list(phrases), device=proc.device
        )
    votes = []
    for start in range(0, len(images) * len(phrases), 12):
        ids = torch.arange(
            start, min(start + 12, len(images) * len(phrases)), device=proc.device
        )
        stage = replace(
            proc.find_stage, img_ids=ids // len(phrases), text_ids=ids % len(phrases)
        )
        outputs = proc.model.forward_grounding(
            backbone_out={**back, **model.text[phrases]},
            find_input=stage,
            geometric_prompt=proc.model._get_dummy_prompt(len(ids)),
            find_target=None,
        )
        presence = outputs["presence_logit_dec"].float().sigmoid().reshape(-1)
        if "semantic_seg" not in outputs:
            raise RuntimeError("The installed SAM 3 segmentation head must emit semantic_seg")
        dense = F.interpolate(
            outputs["semantic_seg"].float(),
            (side, side),
            mode="bilinear",
            align_corners=False,
        )[:, 0].sigmoid()
        scores = outputs["pred_logits"].float().sigmoid().squeeze(-1)
        grounding_ids, instance_ids = torch.where(scores * presence[:, None] > confidence)
        for block in range(0, len(grounding_ids), 64):
            gids = grounding_ids[block : block + 64]
            iids = instance_ids[block : block + 64]
            masks = F.interpolate(
                outputs["pred_masks"][gids, iids, None].float(),
                (side, side),
                mode="bilinear",
                align_corners=False,
            )[:, 0].sigmoid()
            masks *= scores[gids, iids, None, None]
            dense.scatter_reduce_(
                0,
                gids[:, None, None].expand_as(masks),
                masks,
                reduce="amax",
                include_self=True,
            )
        votes.extend((dense * presence[:, None, None]).cpu().numpy())
    packed = np.asarray(votes).reshape(len(images), len(phrases), side, side)
    if not return_states:
        return None, packed
    stored = [
        {
            "original_height": side,
            "original_width": side,
            "backbone_out": pick_batch(back, i, len(images)),
        }
        for i in range(len(images))
    ]
    return stored, packed


def registered_sam(model, images, *, phrases, rotated=False):
    if rotated:
        images = [np.ascontiguousarray(np.rot90(image)) for image in images]
    states, votes = ground_batch(
        model, images, side=SIDE, phrases=phrases, return_states=not rotated
    )
    return states, np.rot90(votes, -1, axes=(-2, -1)) if rotated else votes
