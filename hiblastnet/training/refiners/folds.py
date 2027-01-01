"""Original deterministic source-photo balancing for the three training folds."""

import hashlib
from bisect import bisect_left
from collections import Counter, defaultdict

CUTOFF = (0, 8192, 32768, 131072)


def origin(s):
    if s.startswith("image_"):
        return "image"
    if s.startswith("rectified_") and s[-5:] in ("res57", "res58", "res59"):
        return s[-5:]
    raise ValueError(s)


def group_order(x):
    return hashlib.sha256(("R5-H-fold-20261220-" + str(x)).encode()).hexdigest()


def make_folds(manifest):
    total = defaultdict(Counter)
    for r in manifest:
        if r["split"] != "train":
            continue
        total[r["source_image_id"]].update(
            leaves=1, S=int(r["susceptible_lesion_pixels"]), R=int(r["resistant_lesion_pixels"])
        )
    assert len(total) == 198
    group = defaultdict(list)
    for src, stats in total.items():
        group[origin(src), bisect_left(CUTOFF, stats["S"])].append(src)
    # Maintain exact overall balance and prioritise local stratum balance, then S area.
    all_n = Counter()
    all_s = Counter()
    all_r = Counter()
    folded = []
    for (typ, b), members in sorted(group.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        sub = Counter()
        for src in sorted(members, key=lambda x: (-total[x]["S"], group_order(x))):
            f = min((1, 2, 3), key=lambda a: (all_n[a], sub[a], all_s[a], all_r[a], group_order((a, src))))
            row = dict(source_image_id=src, origin=typ, S_bin=b, fold=f, **total[src])
            folded.append(row)
            all_n[f] += 1
            sub[f] += 1
            all_s[f] += row["S"]
            all_r[f] += row["R"]
        assert max(sub[k] for k in (1, 2, 3)) - min(sub[k] for k in (1, 2, 3)) <= 1
    assert set(all_n.values()) == {66} and sum(r["leaves"] for r in folded) == 503
    # Paired within-stratum swaps preserve memberships per source type and bin.
    cols = ("S", "R", "leaves")
    norms = [sum(r[k] for r in folded) / 3 for k in cols]
    amounts = {f: [sum(r[k] for r in folded if r["fold"] == f) for k in cols] for f in (1, 2, 3)}

    def change(a, b):
        x, y = amounts[a["fold"]], amounts[b["fold"]]
        diff = [b[k] - a[k] for k in cols]
        return sum(2 * d * (i - j + d) / z**2 for i, j, d, z in zip(x, y, diff, norms))

    pairs = [
        (a, b)
        for i, a in enumerate(folded)
        for b in folded[:i]
        if a["origin"] == b["origin"] and a["S_bin"] == b["S_bin"]
    ]
    for _ in range(200):
        delta, i = min((change(a, b), i) for i, (a, b) in enumerate(pairs) if a["fold"] != b["fold"])
        if delta >= -1e-12:
            break
        a, b = pairs[i]
        for j, k in enumerate(cols):
            amounts[a["fold"]][j] += b[k] - a[k]
            amounts[b["fold"]][j] += a[k] - b[k]
        a["fold"], b["fold"] = b["fold"], a["fold"]
    else:
        raise RuntimeError("Partition did not converge")
    return sorted(folded, key=lambda x: x["source_image_id"])
