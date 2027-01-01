"""Recalculate the unfiltered GCNet-S comparisons using only Python 3 and NumPy."""
import csv
import sys
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hiblastnet.utils.records import ABLATIONS as BASE, require_records

ARMS = ("base", "bc", "lc", "A")
SEEDS = (100, 101, 102)
FIELDS = ("n",) + tuple(c+"_"+s for c in "SR" for s in
    "gt pred tp bf cc pc tiny surv small10 one10 one50 fp many10".split())
CONTRASTS = (("bc", "base"), ("lc", "base"), ("A", "bc"))
METRICS = ("F1_50", "Small_R10", "FP_leaf", "Dice", "Small_survival")

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def weights():
    photos, draws = 42, 10000
    ids = np.random.default_rng(20261030).integers(0, photos, (draws, photos))
    counts = np.zeros((draws, photos), np.int16)
    np.add.at(counts,(np.arange(draws)[:,None],ids),1)
    return counts

def pooled(rows,w):
    # One column per leaf. Row zero of w is the unresampled test set.
    a=np.array([[float(r[k]) for k in FIELDS] for r in rows])
    sums=dict(zip(FIELDS,(w@a).T))
    def both(k):
        return sums["S_"+k]+sums["R_"+k]
    n=sums["n"]
    gt,pc,small=both("cc"),both("pc"),both("tiny")
    assert (n[0],gt[0],small[0])==(100,9552,351)
    assert min(gt.min(),pc.min(),small.min(),n.min())>0
    out={c+"_Dice":200*sums[c+"_tp"]/(sums[c+"_gt"]+sums[c+"_pred"]) for c in "SR"}
    out.update(Dice=(out["S_Dice"]+out["R_Dice"])/2,
               Boundary_F1=50*both("bf")/n, Small_survival=100*both("surv")/small,
               Small_R10=100*both("small10")/small, FP_leaf=both("fp")/n,
               Any_R10=100*both("many10")/gt)
    for t in ["10","50"]:
        hit=both("one"+t)
        out["Recall"+t]=100*hit/gt
        out["Precision"+t]=100*hit/pc
        out["F1_"+t]=200*hit/(gt+pc)
    return out

def compute(base=BASE):
    records=[r for r in read(base/"training_counts.csv") if r["key"] in ARMS]
    assert len(records)==1200
    leaves=sorted({(r["source_image_id"],r["sample_id"]) for r in records})
    photos,inv=np.unique([p for p,_ in leaves],return_inverse=True)
    assert (len(leaves),len(photos))==(100,42)
    w=np.vstack([np.ones((1,42)),weights()])[:,inv]
    groups={}
    summary=[]
    for arm in ARMS:
        by_seed=[]
        for seed in SEEDS:
            rows=sorted((r for r in records if r["key"]==arm and int(r["seed"])==seed),
                        key=lambda r:(r["source_image_id"],r["sample_id"]))
            assert [(r["source_image_id"],r["sample_id"]) for r in rows]==leaves
            by_seed.append(pooled(rows,w))
        groups[arm]={k:np.array([m[k] for m in by_seed]) for k in by_seed[0]}
        for metric,arr in groups[arm].items():
            vals=arr[:,0]
            summary.append(dict(model=arm,metric=metric,seed100=vals[0],seed101=vals[1],seed102=vals[2],
                         mean=vals.mean(),sd=vals.std(ddof=1)))
    paired=[]
    for left,right in CONTRASTS:
        for metric in METRICS:
            d=(groups[left][metric]-groups[right][metric]).mean(axis=0)
            assert np.isfinite(d).all()
            lo,hi=np.percentile(d[1:],[2.5,97.5])
            paired.append(dict(contrast=f"{left} - {right}",metric=metric,mean=d[0],ci025=lo,ci975=hi))
    interaction=(groups[ARMS[3]]["Dice"]-groups[ARMS[1]]["Dice"]-
                 groups[ARMS[2]]["Dice"]+groups[ARMS[0]]["Dice"]).mean(axis=0)
    lo,hi=np.percentile(interaction[1:],[2.5,97.5])
    paired.append(dict(contrast="(A - bc) - (lc - base)",metric="Dice",
                       mean=interaction[0],ci025=lo,ci975=hi))
    return summary,paired

def verify(base=BASE):
    results=compute(base)
    # The supporting data also cover inference and supplementary controls.
    for name,rows,key in (("training_by_seed", results[0], "key"),
                          ("training_paired", results[1], "contrast")):
        records=read(base/(name+".csv"))
        saved={(r[key],r["metric"]):r for r in records}
        assert len(saved)==len(records)
        for row in rows:
            label=row["model"] if key=="key" else row["contrast"]
            expected=saved[label,row["metric"]]
            for k,v in row.items():
                if not isinstance(v,str):
                    assert abs(float(expected[k])-v)<1e-8,(name,label,row["metric"],k,v,expected[k])
    return results
if __name__=="__main__":
    try:
        require_records(BASE, "training_counts.csv", "training_by_seed.csv", "training_paired.csv")
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    summary,paired=verify()
    print(f"Verified {len(summary)} training summaries and {len(paired)} contrasts (10,000 photo resamples).")
