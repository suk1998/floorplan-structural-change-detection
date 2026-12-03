"""Tolerant image differences; no wall extraction or structural correspondence."""
import cv2
import numpy as np


def difference_masks(reference, target, valid, cfg):
    """Find unmatched, sufficiently thick dark strokes in both directions."""
    radius = cfg.pixel_tolerance
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

    def ink_mask(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return (gray < cfg.ink_threshold) & (valid > 0)

    reference_ink = ink_mask(reference)
    target_ink = ink_mask(target)
    reference_nearby = cv2.dilate(reference_ink.astype(np.uint8), kernel) > 0
    target_nearby = cv2.dilate(target_ink.astype(np.uint8), kernel) > 0
    added = target_ink & ~reference_nearby
    removed = reference_ink & ~target_nearby

    minimum_radius = cfg.minimum_stroke_width_px / 2
    reference_width = cv2.distanceTransform(reference_ink.astype(np.uint8), cv2.DIST_L2, 3)
    target_width = cv2.distanceTransform(target_ink.astype(np.uint8), cv2.DIST_L2, 3)
    added &= target_width >= minimum_radius
    removed &= reference_width >= minimum_radius
    return added, removed


def change_regions(added, removed, valid, cfg):
    """Group nearby evidence, retaining actual changed pixels and tight boxes."""
    evidence = added | removed
    radius = cfg.grouping_radius
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    grouping = cv2.dilate(evidence.astype(np.uint8), kernel)
    grouping[valid == 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouping, 8)
    sizes = np.bincount(labels[evidence], minlength=count)
    accepted = np.zeros(count, bool)
    regions, suppressed = [], []
    for label in range(1, count):
        x, y, width, height = stats[label, :4]
        area = np.s_[y:y + height, x:x + width]
        member = labels[area] == label
        local_added = added[area] & member
        local_removed = removed[area] & member
        ys, xs = np.where(local_added | local_removed)
        if not len(xs):
            continue
        types = (["added"] if local_added.any() else []) + (["removed"] if local_removed.any() else [])
        region = {"bbox": [int(x + xs.min()), int(y + ys.min()),
                           int(x + xs.max() + 1), int(y + ys.max() + 1)],
                  "change_type": types, "change_types": types,
                  "added_pixels": int(local_added.sum()),
                  "removed_pixels": int(local_removed.sum()),
                  "changed_pixels": int(sizes[label])}
        if sizes[label] < cfg.min_change_area:
            suppressed.append({**region, "reason": "below_min_change_area"})
        else:
            accepted[label] = True
            regions.append(region)
    regions.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
    for index, region in enumerate(regions, 1):
        region["change_id"] = f"CR{index:03}"
    keep = accepted[labels]
    return regions, added & keep, removed & keep, suppressed
