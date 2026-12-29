"""Recompute paper evidence offline. Only NumPy and Matplotlib are required."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent / "evidence"
METRICS = ["stoi", "pesq", "dnsmos"]


def rows(name):
    with (ROOT / (name+".csv")).open() as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((ROOT / (name+".json")).read_text())


def values(r):
    x = [float(r[m]) for m in METRICS]
    assert np.isfinite(x).all()
    return x


def plot(groups, effects, pooled):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.84), sharey=True)
    fig.subplots_adjust(left=.09, right=.975, top=.85, bottom=.17, wspace=.20)
    for i, ax in enumerate(axes):
        ax.set_title(["STOI", "PESQ-WB", "DNSMOS OVR"][i], weight="bold", fontsize=9)
        ax.set_yticks(range(9), [*groups, "Pooled"])
        ax.set_ylim(8.65,-.6)
        ax.axvline(0, color="#405468", lw=.8)
        ax.axhline(7.53, color="#8796a1", lw=.55)
        ax.hlines(range(8),0,effects[:,i], color="#9ac9c5",lw=1.2)
        ax.scatter(effects[:,i],range(8),c="#086c68",s=14)
        mean,lo,hi=pooled[i]
        ax.errorbar(mean,8,xerr=[[mean-lo],[hi-mean]],fmt="D",color="#9f4a0e",capsize=2,ms=4,lw=1.5)
        if i==0:
            ax.set_xticks([0,.004,.008,.012])
        ax.set_xlim(left=-.00001)
        ax.tick_params(length=0,pad=3)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",lw=.5,color="#ccd5d9")
        ax.set_axisbelow(True)
    fig.savefig("speakers.pdf")


def native(split,n,k,hops):
    records={}
    for r in rows("paired_scores"):
        if r["split"]!=split:
            continue
        key=(r["id"],r["speaker"],int(r["frames"]))
        scores=records.setdefault(key,{})
        assert r["system"] not in scores
        scores[r["system"]]=values(r)
    assert len(records)==len({r[0] for r in records})==n and sum(r[2] for r in records)==hops
    ids={r[0] for r in records}
    sp=np.array([r[1] for r in records])
    groups=np.unique(sp)
    assert len(groups)==k
    names=set(next(iter(records.values())))
    assert len(names)==9 and all(set(s)==names for s in records.values())
    x={name: np.array([rec[name] for rec in records.values()]) for name in names}
    for name in sorted(x):
        print(split,name,x[name].mean(0))
    for r in rows("means"):
        if r["split"]==split:
            v=x[r["system"]][:,METRICS.index(r["metric"])]
            np.testing.assert_allclose([v.mean(),v.std(ddof=1)],[float(r["mean"]),float(r["sample_sd"])],atol=1e-10)
    # Draw clusters with replacement and weight by their original sentence counts.
    membership=(groups[:,None]==sp).astype(float)
    counts=np.random.default_rng(1443).multinomial(k,np.ones(k)/k,4000)
    weights=counts@membership
    weights/=weights.sum(1,keepdims=True)
    for pair in sorted({r["contrast"] for r in rows("contrasts") if r["split"]==split}):
        a,b=pair.split(" minus ")
        d=x[a]-x[b]
        effects=membership@d/membership.sum(1,keepdims=True)
        stats=np.vstack([d.mean(0),np.quantile(weights@d,[.025,.975],axis=0)]).T
        saved=[r for r in rows("contrasts") if r["split"]==split and r["contrast"]==pair]
        assert [r["metric"] for r in saved]==METRICS
        for i,r in enumerate(saved):
            np.testing.assert_allclose(stats[i],[float(r[j]) for j in ("delta","low95","high95")],atol=1e-10)
            assert int(r["positive_speaker_means"])==sum(effects[:,i]>0)
        print(pair,stats)
        if pair=="repair minus emb":
            if split=="test":
                print(groups,effects)
                plot(groups,effects,stats)
            else:
                frozen=load("frozen")
                np.testing.assert_allclose(stats[:,0],[frozen["validation_delta"][m] for m in METRICS])
                assert np.all(stats[:,0]>0) and "repair" in frozen["models"]
                context=rows("context")
                assert {r["id"] for r in context}==ids and len(context)==200
                same=np.array([[int(r[f"same_{j}"]) for j in range(6)] for r in context])
                print("unchanged IDs",same.sum(),same.size,"whole tuples",same.all(1).sum())
    return ids


def main():
    for name in ("token","emb","repair"):
        run=load(name)
        best=float("inf")
        assert len(run["log"])==32
        for epoch,r in enumerate(run["log"],1):
            assert epoch==r["epoch"]
            if r["valid"] < best-.0001:
                best,at=r["valid"],epoch
        assert best==run["best"] and at==run["at"]
        print(name,at,best)
    dev=native("validation",200,10,94295)
    test=native("test",651,8,374876)
    assert dev.isdisjoint(test)
    lengths={}
    for codec in ("encodec","facodec"):
        for name in ("repeat","lm","oracle","full_oracle"):
            data=[r for r in rows("block_scores") if r["codec"]==codec and r["system"]==name]
            assert len(data)==651 and {r["id"] for r in data}==test
            sizes={r["id"]:int(r["samples_scored"]) for r in data}
            assert sum(sizes.values())==23147*3200 and (not lengths or sizes==lengths)
            lengths=sizes
            print(codec,name,np.mean([values(r) for r in data],0))
    print("All checks passed")


if __name__=="__main__":
    main()
