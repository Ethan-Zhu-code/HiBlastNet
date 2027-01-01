"""Raster-order eight-connected lesion measurements at the native resolution."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ..leaf_grading import grade_leaf, major_axis_px

LOCATIONS = ("healthy", "edge", "background", "other")
SIZES = ((1, 32), (33, 128), (129, 512), (513, 2**31 - 1))


def length_mm(binary):
    return major_axis_px(binary) / 60


def grade(d):
    return grade_leaf(d["R_n"], d["S_n"], d["R_l"], d["S_l"], d["S_ret"] / 100)


class Lesions:
    def __init__(self, mask, label, boundaries=True):
        binary = cv2.compare(mask, label, cv2.CMP_EQ)
        n, self.ids, self.stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
            binary, 8, cv2.CV_32S, cv2.CCL_SAUF
        )
        self.area = self.stats[:, 4].astype(np.int64)
        self.area[0] = 0
        self.length = np.zeros(n)
        for i in range(1, n):
            self.length[i] = length_mm(self.part(i).astype(np.uint8))
        if boundaries:
            self.boundary = cv2.subtract(
                binary,
                cv2.erode(binary, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0),
            )
            self.dilated = cv2.dilate(self.boundary, np.ones((5, 5), np.uint8))

    def slices(self, i):
        x, y, w, h = self.stats[i, :4]
        return np.s_[y : y + h, x : x + w]

    def part(self, i):
        return self.ids[self.slices(i)] == i

    def describe(self, name, min_area, support):
        keep = self.area >= min_area
        return {
            name + "_n": int(keep.sum()),
            name + "_l": float(self.length[keep].max(initial=0.0)),
            name + "_ret": 100.0 * int(self.area[keep].sum()) / support,
            name + "_raw": 100.0 * int(self.area.sum()) / support,
        }


def boundary_score(target, pred):
    a = cv2.countNonZero(target.boundary)
    b = cv2.countNonZero(pred.boundary)
    p = cv2.countNonZero(cv2.bitwise_and(pred.boundary, target.dilated)) / b if b else 0.0
    r = cv2.countNonZero(cv2.bitwise_and(target.boundary, pred.dilated)) / a if a else 0.0
    score = 2 * p * r / (p + r) if p + r else float(a == b == 0)
    return score


def match(ga, pa, g, p, iou, threshold, cut):
    keep = (iou >= threshold) & (pa[p] >= cut)
    if not keep.any():
        return np.zeros(len(ga), dtype=bool)
    graph = csr_matrix(
        (np.ones(keep.sum(), np.int8), (g[keep] - 1, p[keep] - 1)), shape=(len(ga) - 1, len(pa) - 1)
    )
    graph.sort_indices()
    return np.r_[False, maximum_bipartite_matching(graph, perm_type="column") >= 0]


def overlap_graph(gt_ids, pred_ids, ga, pa):
    overlap = (gt_ids > 0) & (pred_ids > 0)
    code, inter = np.unique(
        gt_ids[overlap].astype(np.int64) * len(pa) + pred_ids[overlap], return_counts=True
    )
    g, p = np.divmod(code, len(pa))
    iou = inter / (ga[g] + pa[p] - inter)
    return g, p, iou, inter


def compare(target, pred):
    ga, pa = target.area, pred.area
    g, p, iou, inter = overlap_graph(target.ids, pred.ids, ga, pa)
    pred.overlaps_gt = np.zeros(len(pa), bool)
    pred.overlaps_gt[p] = True
    tiny = (ga > 0) & (ga <= 32)
    bf = boundary_score(target, pred)
    values = dict(
        gt=ga.sum(),
        pred=pa.sum(),
        tp=inter.sum(),
        cc=len(ga) - 1,
        tiny=tiny.sum(),
        many10=len(np.unique(g[iou >= 0.1])),
        bf=bf,
    )
    memberships = {}
    for cut, tag in [(1, ""), (24, "_filtered"), (72, "_72")]:
        touched = np.zeros_like(ga, dtype=bool)
        touched[g[pa[p] >= cut]] = True
        values["pc" + tag] = (pa >= cut).sum()
        values["fp" + tag] = np.sum((pa >= cut) & ~pred.overlaps_gt)
        values["surv" + tag] = (touched & tiny).sum()
        memberships["touched" + tag] = touched
        for threshold, label in ((0.1, "10"), (0.5, "50")):
            hit = match(ga, pa, g, p, iou, threshold, cut)
            values["one" + label + tag] = hit.sum()
            values["small" + label + tag] = np.sum(hit & tiny)
            memberships["hit" + label + tag] = hit
    return values, memberships


def fp_events(pred, ref, edge):
    for i in np.flatnonzero((pred.area > 0) & ~pred.overlaps_gt):
        x, y, w, h, area = map(int, pred.stats[i])
        sl, part = pred.slices(i), pred.part(i)
        votes = np.bincount(ref[sl][part], minlength=4)
        loc = ("background", "healthy", "other", "other")[votes.argmax()]
        if loc == "healthy" and 2 * edge[sl][part].sum() >= area:
            loc = "edge"
        yield dict(
            component=int(i),
            area=area,
            x=x,
            y=y,
            w=w,
            h=h,
            location=loc,
            band="01-23" if area < 24 else "24-71" if area < 72 else "72+",
        )


def measure(ref, pred):
    """Measure one frozen mask pair. Group by reference size *after* maximum matching."""
    if ref.ndim != 2 or pred.shape != ref.shape or ref.dtype != np.uint8 or pred.dtype != np.uint8:
        raise ValueError("Expected two same-sized single-channel uint8 masks")
    if not ref.size or ref.max() > 3 or pred.max() > 3:
        raise ValueError("Masks must contain class labels 0–3")
    record = {"n": 1}
    table = np.bincount((ref * 4 + pred).ravel(), minlength=16).reshape(4, 4)
    for index, name in enumerate(("bg", "healthy", "S", "R")):
        record[name + "_gt"] = int(table[index].sum())
        record[name + "_pred"] = int(table[:, index].sum())
        record[name + "_tp"] = int(table[index, index])
    edge = cv2.distanceTransform((ref > 0).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 8
    for label, mask in (("ref", ref), ("pred", pred)):
        support = cv2.countNonZero(mask)
        if support == 0:
            raise ValueError(f"Undefined measurements: empty {label} leaf foreground")
        record[label + "_support"] = support
    for index, name in enumerate("SR", 2):
        target, estimate = Lesions(ref, index), Lesions(pred, index)
        metrics, membership = compare(target, estimate)
        record.update({name + "_" + k: v for k, v in metrics.items()})
        for lo, hi in SIZES:
            keep = (target.area >= lo) & (target.area <= hi)
            prefix = f"{name}_size{lo}_"
            record[prefix + "count"] = int(keep.sum())
            for tag in ("10", "50"):
                record[prefix + "hit" + tag] = int(membership["hit" + tag][keep].sum())
        for label, part in (("pred", estimate), ("ref", target)):
            desc = part.describe(name, 24, record[label + "_support"])
            record.update({label + "_" + k: v for k, v in desc.items()})
        events = list(fp_events(estimate, ref, edge))
        for area in (1, 24, 72):
            locations = Counter(event["location"] for event in events if event["area"] >= area)
            for loc in LOCATIONS:
                record[f"{name}_fp{area}_{loc}"] = locations[loc]
        del target, estimate
    for label in ("ref", "pred"):
        record[label + "_grade"] = grade(
            {k[len(label) + 1 :]: v for k, v in record.items() if k.startswith(label + "_")}
        )
    for k in ("raw", "ret"):
        record[f"total_{k}_err"] = sum(record[f"pred_{c}_{k}"] - record[f"ref_{c}_{k}"] for c in "SR")
    record["restricted_err"] = (
        100.0 * table[1:, 2:].sum() / record["ref_support"] - record["ref_S_raw"] - record["ref_R_raw"]
    )
    for label in ("S", "R", "total"):
        err = sum(record[f"pred_{c}_n"] - record[f"ref_{c}_n"] for c in ("SR" if label == "total" else label))
        record[label + "_count_bias"] = err
        record[label + "_count_MAE"] = abs(err)
    return record


def summarize(records):
    measures = aggregate(records, np.ones((1, len(records))))
    return {name: float(value[0]) if np.isfinite(value[0]) else None for name, value in measures.items()}


def weights(sources, rng_seed, draws=10000):
    unique, idx = np.unique(sources, return_inverse=True)
    n = len(unique)
    samples = np.random.default_rng(rng_seed).integers(0, n, size=(draws, n))
    mult = np.zeros((draws, n), np.int16)
    np.add.at(mult, (np.arange(draws)[:, None], samples), 1)
    # The first row is the full sample, the last n rows remove one source at a time.
    w = np.vstack([np.ones((1, n)), mult, 1 - np.eye(n)])[:, idx]
    return w, unique, mult


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def aggregate(group, w):
    v = {}

    def col(k):
        return np.array([float(r[k]) for r in group])

    for c in ("bg", "healthy", "S", "R"):
        for field in ("gt", "pred", "tp"):
            v[c + "_" + field] = col(c + "_" + field)
    for c in "SR":
        for k in ("bf", "tiny", "cc", "many10"):
            v[c + "_" + k] = col(c + "_" + k)
        for tag in ("", "_filtered", "_72"):
            for k in ("surv", "one10", "one50", "small10", "small50", "pc", "fp"):
                v[c + "_" + k + tag] = col(c + "_" + k + tag)
        for k, label in [("n", "count"), ("l", "length"), ("raw", "area"), ("ret", "retained")]:
            error = col("pred_" + c + "_" + k) - col("ref_" + c + "_" + k)
            v[c + "_" + label + "_MAE"] = np.abs(error)
            v[c + "_" + label + "_bias"] = error
        for t in (1, 24, 72):
            for loc in LOCATIONS:
                key = f"{c}_fp{t}_{loc}"
                v[key] = col(key)
    for c in ("S", "R", "total"):
        error = sum(col(q + "_pc") - col(q + "_cc") for q in ("SR" if c == "total" else c))
        v[c + "_raw_count_bias"] = error
        v[c + "_raw_count_MAE"] = np.abs(error)
        v[c + "_count_bias"] = col(c + "_count_bias")
        v[c + "_count_MAE"] = col(c + "_count_MAE")
    for k, title in [
        ("total_raw_err", "total_area"),
        ("total_ret_err", "total_retained"),
        ("restricted_err", "restricted_area"),
    ]:
        e = col(k)
        v[title + "_bias"], v[title + "_MAE"], v[title + "_mse"] = e, np.abs(e), e**2
    a, b = col("ref_grade"), col("pred_grade")
    v.update(
        n=col("n"),
        exact=(a == b),
        within=(abs(a - b) <= 1),
        grade_MAE=abs(a - b),
        grade_bias=b - a,
        ref=a,
        pred=b,
        squares=a * a + b * b,
        loss=(a - b) ** 2,
        low=(a <= 3),
        hit_low=((a <= 3) & (a == b)),
        high=(a >= 4),
        hit_high=((a >= 4) & (a == b)),
        negative=(a == 0),
        false_alert=((a == 0) & (b > 0)),
    )
    y = dict(zip(v, (w @ np.stack(list(v.values()), axis=1)).T))
    n = y["n"]

    def both(k):
        return y["S_" + k] + y["R_" + k]

    m = {}
    for c in ("bg", "healthy", "S", "R"):
        m[c + "_Dice"] = 200 * ratio(y[c + "_tp"], y[c + "_gt"] + y[c + "_pred"])
    m["Dice"] = (m["S_Dice"] + m["R_Dice"]) / 2
    m["R_pixel_precision"] = 100 * ratio(y["R_tp"], y["R_pred"])
    m["R_pixel_recall"] = 100 * ratio(y["R_tp"], y["R_gt"])
    m["R_pixel_TP_leaf"] = y["R_tp"] / n
    m["R_pixel_FP_leaf"] = (y["R_pred"] - y["R_tp"]) / n
    m["Four_class_Dice"] = (m["bg_Dice"] + m["healthy_Dice"] + m["S_Dice"] + m["R_Dice"]) / 4
    m["Boundary_F1"] = 50 * both("bf") / n
    m["Any_R10"] = 100 * ratio(both("many10"), both("cc"))
    for tag, suffix, t in (("", "", 1), ("_filtered", "_24", 24), ("_72", "_72", 72)):
        m["FP_leaf" + suffix] = both("fp" + tag) / n
        m["Small_survival" + suffix] = 100 * ratio(both("surv" + tag), both("tiny"))
        for c in "SR":
            m[c + "_FP_leaf" + suffix] = y[c + "_fp" + tag] / n
            m[c + "_Boundary_F1"] = 100 * y[c + "_bf"] / n
        for loc in LOCATIONS:
            m["FP_" + loc + suffix] = both(f"fp{t}_{loc}") / n
        for key in ("10", "50"):
            hit = both("one" + key + tag)
            m["Small_R" + key + suffix] = 100 * ratio(both("small" + key + tag), both("tiny"))
            m["TinyR_R" + key + suffix] = 100 * ratio(y["R_small" + key + tag], y["R_tiny"])
            m["Recall" + key + suffix] = 100 * ratio(hit, both("cc"))
            m["Precision" + key + suffix] = 100 * ratio(hit, both("pc" + tag))
            m["F1_" + key + suffix] = 200 * ratio(hit, both("cc") + both("pc" + tag))
            for c in "SR":
                h = y[c + "_one" + key + tag]
                m[c + "_Recall" + key + suffix] = 100 * ratio(h, y[c + "_cc"])
                m[c + "_Precision" + key + suffix] = 100 * ratio(h, y[c + "_pc" + tag])
                m[c + "_F1_" + key + suffix] = 200 * ratio(h, y[c + "_cc"] + y[c + "_pc" + tag])
    for k in y:
        if k.endswith(("_MAE", "_bias")):
            m[k] = y[k] / n
        elif k.endswith("_mse"):
            m[k[:-3] + "RMSE"] = np.sqrt(y[k] / n)
    m["grade_exact"] = 100 * y["exact"] / n
    m["within_one"] = 100 * y["within"] / n
    m["QWK"] = 1 - ratio(n * y["loss"], n * y["squares"] - 2 * y["ref"] * y["pred"])
    for k in ("low", "high"):
        m["exact_" + k] = 100 * ratio(y["hit_" + k], y[k])
    m["grade0_false_alert"] = 100 * ratio(y["false_alert"], y["negative"])
    return m
