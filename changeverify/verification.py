"""Reciprocal persistence and directed endpoint competition on a 256² grid."""

import cv2
import numpy as np

GRID = 32
SIZE = 256
MIN_AREA = 8
SEED_MARGIN = 0.2
CUTOFF = 0.315


def strongest(values, eligible):
    if not eligible.any():
        return None
    y, x = np.unravel_index(np.where(eligible, values, -np.inf).argmax(), eligible.shape)
    return int(x), int(y)


def align(mask, dy, dx):
    y, x = np.indices(mask.shape, dtype=np.float32)
    return (
        cv2.remap(
            mask.astype(np.uint8),
            x + dx.astype(np.float32),
            y + dy.astype(np.float32),
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        > 0
    )


def same_regions(first, last, ratio):
    _, a, stats_a, _ = cv2.connectedComponentsWithStats(first.astype(np.uint8), connectivity=8)
    count_b, b, stats_b, _ = cv2.connectedComponentsWithStats(
        last.astype(np.uint8), connectivity=8
    )
    area_a, area_b = stats_a[:, cv2.CC_STAT_AREA], stats_b[:, cv2.CC_STAT_AREA]
    common = first & last
    keys, frequencies = np.unique(
        (a[common].astype(np.int64) * count_b + b[common]), return_counts=True
    )
    ai, bi = np.divmod(keys, count_b)
    iou = frequencies / np.maximum(1, area_a[ai] + area_b[bi] - frequencies)
    retain = (iou >= ratio) & (frequencies >= 30)
    selected = common & np.isin(a.astype(np.int64) * count_b + b, keys[retain])
    return selected, int(retain.sum())


def category_correspondence(raw, media):
    return next(category_correspondence_sweep(raw, media, (1,)))


def category_correspondence_sweep(raw, media, radii, *, include_appearance=False):
    """Match class-compatible patches in progressively larger search windows."""
    if (
        not radii
        or tuple(sorted(set(radii))) != tuple(radii)
        or radii[0] < 0
        or radii[-1] >= GRID
    ):
        raise ValueError("Expected unique increasing patch radii in [0, GRID)")
    layers = np.asarray(
        [
            [cv2.resize(layer, (GRID, GRID), interpolation=cv2.INTER_AREA) for layer in day]
            for day in media
        ]
    )
    category = layers.argmax(1)
    posterior = (layers + 0.055) / (layers + 0.055).sum(1, keepdims=True)
    vector = raw.reshape(2, GRID, GRID, -1)
    vector = vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-8)
    x, y = np.meshgrid(np.arange(GRID), np.arange(GRID))
    best = np.full((2, GRID, GRID), -np.inf, dtype=vector.dtype)
    strength = np.zeros_like(best)
    addresses = np.broadcast_to(y * GRID + x, best.shape).copy()
    step = SIZE // GRID
    if include_appearance:
        appearance = np.full_like(best, -np.inf)
        appearance_addresses = addresses.copy()

    def spread(ar):
        return ar.reshape(2, GRID, GRID).repeat(step, axis=1).repeat(step, axis=2)

    def witness(matches, strength, valid, minimum, cycle_tolerance):
        target = matches.reshape(2, -1)
        valid = valid.reshape(2, -1)
        sim = strength.reshape(2, -1)
        reverse = np.take_along_axis(target[::-1], target, axis=1)
        reverse_strength = np.take_along_axis(sim[::-1], target, axis=1)
        reverse_valid = np.take_along_axis(valid[::-1], target, axis=1)
        cycle = (
            np.abs(reverse // GRID - y.ravel()) + np.abs(reverse % GRID - x.ravel())
        ) <= cycle_tolerance
        support = valid & reverse_valid & cycle & (np.minimum(sim, reverse_strength) >= minimum)
        return (
            spread((target // GRID - y.ravel()) * step),
            spread((target % GRID - x.ravel()) * step),
            spread(support),
        )

    for radius in range(radii[-1] + 1):
        if radius == 0:
            shifts = ((0, 0),)
        elif radius == 1:
            shifts = (
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            )
        else:
            shifts = (
                (dy, dx)
                for dy in range(-radius, radius + 1)
                for dx in range(-radius, radius + 1)
                if max(abs(dy), abs(dx)) == radius
            )
        for dy, dx in shifts:
            sx, sy = x + dx, y + dy
            interior = (sx >= 0) & (sx < GRID) & (sy >= 0) & (sy < GRID)
            sx, sy = sx.clip(0, GRID - 1), sy.clip(0, GRID - 1)
            cosine = (vector * vector[::-1, sy, sx]).sum(-1)
            same = category == category[::-1, sy, sx]
            overlap = (posterior * posterior[::-1][:, :, sy, sx]).sum(1)
            rank = cosine + 0.18 * overlap - 0.018 * (abs(dx) + abs(dy))
            wins = interior & same & (rank > best)
            np.copyto(best, rank, where=wins)
            np.copyto(strength, cosine, where=wins)
            np.copyto(addresses, sy * GRID + sx, where=wins)
            if include_appearance:
                wins = interior & (cosine > appearance)
                np.copyto(appearance, cosine, where=wins)
                np.copyto(appearance_addresses, sy * GRID + sx, where=wins)
        if radius in radii:
            semantic = witness(addresses, strength, np.isfinite(best), 0.735, 1)
            if include_appearance:
                # A strict reverse return makes the forward and reverse appearance cosines identical.
                visual = witness(
                    appearance_addresses,
                    appearance,
                    np.isfinite(appearance),
                    1 - CUTOFF,
                    0,
                )
                yield semantic, visual
            else:
                yield semantic


def paired_object_evidence(votes, raw):
    """Return the class-specific veto mask and two registered semantic score maps."""
    lower, upper = votes.min(0), votes.max(0)
    media = 0.72 * lower + 0.28 * upper
    best = media.argmax(1)
    peak = media.max(1)
    runner = np.partition(media, -2, axis=1)[:, -2]
    trusted = (peak >= 0.247) & (peak - runner >= 0.046)
    transport = category_correspondence(raw, media)
    shift_y, shift_x, cycle = transport
    layers = []
    for c in range(media.shape[1]):
        endpoint = (best == c) & trusted & ((upper[:, c] - lower[:, c]) <= 0.23)
        transported = np.stack([align(endpoint[1 - d], shift_y[d], shift_x[d]) for d in (0, 1)])
        # Two resolved directions are needed so a local shift cannot send a boundary into the wrong object.
        mutual = endpoint & transported & cycle
        first, _ = same_regions(endpoint[0], transported[0], 0.49)
        last, _ = same_regions(endpoint[1], transported[1], 0.49)
        layers.append(first & last & mutual.all(0))
    return np.stack(layers), media


def subregions(evidence, allow, candidate, stable):
    total, labels, stats, _ = cv2.connectedComponentsWithStats(
        allow.astype(np.uint8), connectivity=8
    )
    cores = allow & candidate & (evidence >= SEED_MARGIN)
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < MIN_AREA:
            continue
        box = np.s_[y : y + h, x : x + w]
        local = labels[box] == label
        if np.count_nonzero(cores[box] & local) < max(2, 0.1 * area):
            continue
        region = np.zeros(allow.shape, dtype=bool)
        region[box] = local
        depth = cv2.distanceTransform(local.astype(np.uint8), cv2.DIST_L2, 5)
        px, py = strongest(depth * evidence[box], local & cores[box])
        seed = (x + px, y + py)
        ring = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        forbidden = stable & ring
        neg = strongest(
            cv2.distanceTransform(forbidden.astype(np.uint8), cv2.DIST_L2, 5), forbidden
        )
        yield region, seed, neg


def proposals(persistent, states, gate, *, cpv=True, shc=True):
    """Return (category, signed evidence, region, positive, negative) jobs per date."""
    if not cpv:
        persistent = np.zeros_like(persistent)
    # The seed must favor opposite endpoint states and survive a persistent-object check.
    jobs = [[], []]
    for category in range(states.shape[1]):
        own = states[:, category]
        rivals = np.delete(states, category, axis=1).max(1)
        change = np.minimum.reduce((own - own[::-1], own - rivals, rivals[::-1] - own[::-1]))
        if not shc:
            change = own - own[::-1]
        for date in (0, 1):
            evidence = np.where(persistent[category], -own[date], change[date])
            eligible = (own[date] >= 0.4) & (evidence > 0.05)
            for region, seed, negative in subregions(
                evidence, eligible, gate, persistent[category]
            ):
                proposal = (evidence, region, seed, negative)
                jobs[date].append((category, *proposal))
    return jobs


def outline(proposals, pack, shape):
    packed = np.zeros((2, *shape), dtype=np.uint16)
    for date, jobs in enumerate(proposals):
        for (cls, *_), mask in zip(jobs, pack[date], strict=True):
            packed[date, mask] |= np.uint16(1 << cls)
    return packed


def ordered(packed, semantic):
    """Use the most confident admitted endpoint and the strongest distinct counterpart."""
    ids = np.arange(1, semantic.shape[1] + 1, dtype=np.uint8)
    indices = np.arange(len(ids))[:, None, None]
    active = (packed[:, None] & (1 << indices)) != 0
    ranked = np.where(active, semantic, -1.0)
    late = ranked[1].max(0) > ranked[0].max(0)
    winner = np.where(late, ranked[1].argmax(0), ranked[0].argmax(0))
    other_active = np.where(late, active[0], active[1]) & (indices != winner)
    eligible = np.where(other_active.any(0), other_active, indices != winner)
    other = np.where(eligible, np.where(late, semantic[0], semantic[1]), -1.0).argmax(0)
    result = np.stack((ids[np.where(late, other, winner)], ids[np.where(late, winner, other)]))
    return result * (packed != 0).any(0)
