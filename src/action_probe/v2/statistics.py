"""Video-level confidence intervals and paired significance tests."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, returned in original order."""
    p=np.asarray(p_values,dtype=float); order=np.argsort(p); m=len(p); adjusted=np.empty(m); running=0.
    for rank,index in enumerate(order):
        running=max(running,(m-rank)*p[index]); adjusted[index]=min(1.,running)
    return adjusted.tolist()


def video_bootstrap(frame, metric, resamples=1000, seed=2025, strata="true_class"):
    """Bootstrap video units within class for one model-condition metric."""
    rng=np.random.default_rng(seed); rows=[]
    strata_cols=[strata] if strata and strata in frame else []
    for (model,condition),group in frame.groupby(["model","condition"]):
        unit=group.groupby([*strata_cols,"video"],as_index=False)[metric].mean()
        groups=[g[metric].to_numpy() for _,g in unit.groupby(strata_cols[0])] if strata_cols else [unit[metric].to_numpy()]
        estimate=float(unit[metric].mean()); draws=np.empty(resamples)
        for i in range(resamples): draws[i]=np.mean(np.concatenate([rng.choice(values,len(values),replace=True) for values in groups]))
        rows.append({"model":model,"condition":condition,"metric":metric,"estimate":estimate,
                     "ci95_low":float(np.quantile(draws,.025)),"ci95_high":float(np.quantile(draws,.975)),"n_videos":len(unit)})
    return pd.DataFrame(rows)


def paired_mcnemar(frame, metric="top1_correct"):
    """Video-paired exact McNemar tests against original, Holm adjusted by model."""
    unit=frame.groupby(["model","video","condition"],as_index=False)[metric].mean()
    wide=unit.pivot(index=["model","video"],columns="condition",values=metric)
    records=[]
    for model in wide.index.get_level_values(0).unique():
        block=wide.xs(model,level="model")
        if "original" not in block: continue
        for condition in block.columns:
            if condition=="original":continue
            paired=block[["original",condition]].dropna().ge(.5)
            b=int(((paired.original)&(~paired[condition])).sum()); c=int(((~paired.original)&(paired[condition])).sum())
            p=float(binomtest(min(b,c),b+c,.5).pvalue) if b+c else 1.
            records.append({"model":model,"condition":condition,"n_pairs":len(paired),"original_only_correct":b,
                            "condition_only_correct":c,"p_value":p})
    result=pd.DataFrame(records)
    if not result.empty:
        result["p_holm"] = np.nan
        for _,indices in result.groupby("model").groups.items():
            result.loc[indices,"p_holm"] = holm_adjust(result.loc[indices,"p_value"].tolist())
    return result
