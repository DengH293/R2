"""Training-only point removal for KITTI; preserves rigid ground-truth transform."""

import numpy as np
from scipy.spatial import cKDTree


def overlap_fraction(src, tgt, rotation, translation, radius, probes=2048):
    """Bidirectional GT nearest-neighbor support using evenly spaced queries."""
    aligned = src @ rotation.T + translation

    def fraction(a, b):
        query = a[np.linspace(0, len(a) - 1, min(probes, len(a)), dtype=int)]
        distances = cKDTree(b).query(query, workers=1)[0]
        return float(np.mean(distances < radius))

    return np.array([fraction(aligned, tgt), fraction(tgt, aligned)])


def augment_pair(src, tgt, rotation, translation, rng, cfg):
    original = (src, tgt)
    report = dict(
        enabled=True, accepted=False, attempts=0, operations=[], reason="no_proposal"
    )
    baseline = None
    for attempt in range(cfg["max_attempts"]):
        clouds = []
        operations = []
        for view, points in enumerate(original):
            p = points
            if rng.random() < cfg["crop_probability"]:
                angle = rng.uniform(-np.pi, np.pi)
                direction = np.array([np.cos(angle), np.sin(angle)])
                projection = p[:, :2] @ direction
                keep = rng.uniform(*cfg["crop_keep_range"])
                p = p[projection >= np.quantile(projection, 1 - keep)]
                operations.append(f"{view}:crop")
            if rng.random() < cfg["cutout_probability"]:
                anchor = p[rng.integers(len(p))]
                distance = np.sum((p - anchor) ** 2, axis=1)
                remove = rng.uniform(*cfg["cutout_remove_range"])
                p = p[distance > np.quantile(distance, remove)]
                operations.append(f"{view}:cutout")
            if rng.random() < cfg["density_probability"]:
                keep = rng.uniform(*cfg["density_keep_range"])
                selected = rng.choice(len(p), max(1, int(len(p) * keep)), replace=False)
                p = p[np.sort(selected)]
                operations.append(f"{view}:density")
            clouds.append(p)
        report["attempts"] = attempt + 1
        if not operations:
            return src, tgt, report
        if any(
            len(p) < cfg["min_points"] or len(p) < len(o) * cfg["min_total_keep"]
            for p, o in zip(clouds, original)
        ):
            report["reason"] = "point_count_guard"
            continue
        if baseline is None:
            baseline = overlap_fraction(
                src,
                tgt,
                rotation,
                translation,
                cfg["overlap_radius_m"],
                cfg["overlap_probes"],
            )
            report["original_overlap"] = baseline.tolist()
            if np.min(baseline) < cfg["min_overlap"]:
                report["reason"] = "original_low_overlap"
                return src, tgt, report
        support = overlap_fraction(
            *clouds,
            rotation,
            translation,
            cfg["overlap_radius_m"],
            cfg["overlap_probes"],
        )
        minimum = np.maximum(cfg["min_overlap"], baseline * cfg["min_relative_overlap"])
        if np.all(support >= minimum):
            report.update(
                accepted=True,
                operations=operations,
                reason="accepted",
                augmented_overlap=support.tolist(),
                required_overlap=minimum.tolist(),
                points_before=[len(p) for p in original],
                points_after=[len(p) for p in clouds],
            )
            return *clouds, report
        report["reason"] = "overlap_guard"
    return src, tgt, report
