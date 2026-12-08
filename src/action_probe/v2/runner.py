"""V2 data loading, inference, statistics and report generation."""

import json
import hashlib
import logging
import random
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from ..data import build_test_clips, read_clip
from .models import load_kinetics, load_ssv2, resolve_exact
from .perturb import perturb_clip
from .statistics import paired_mcnemar, video_bootstrap

LOG = logging.getLogger(__name__)


def _normalize_ssv2_label(value):
    """Normalize optional brackets around any SSv2 placeholder for dataset matching."""
    unbracketed = re.sub(r"\[([^\]]+)\]", r"\1", str(value))
    return " ".join(unbracketed.split()).casefold()


def _top_predictions(logits, k=5):
    """Return a scalar top-1 class index and a list of the top-k class indices."""
    indices = logits.topk(k).indices.tolist()
    return int(indices[0]), [int(index) for index in indices]


def _cache_video(path: Path, cache_dir: Path, frames: int) -> torch.Tensor:
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest=hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    key = f"{digest}_{path.stat().st_size}_{path.stat().st_mtime_ns}_{frames}.pt"
    target = cache_dir / key
    if target.exists():
        return torch.load(target, map_location="cpu", weights_only=True)
    clip = read_clip(path, frames)
    torch.save(clip, target)
    return clip


def _device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def _run_kinetics(config, cap, device, out):
    ds, exp = config["dataset"], config["experiment"]
    class_map = config["classes"]
    clips = build_test_clips(ds["root"], ds["test_list"], list(class_map),
                             cap or ds.get("clips_per_class", 25), ds["selection_seed"])
    rows, failures = [], []
    for model_name in config["models"]["kinetics"]:
        model, processor, categories, processor_kind = load_kinetics(model_name, device)
        if len(categories) != 400:
            raise ValueError(f"{model_name} exposes {len(categories)} labels; expected the full Kinetics-400 output")
        target = {cls: spec["kinetics_labels"] for cls, spec in class_map.items()}
        resolved = resolve_exact(categories, target)
        union = sorted({idx for values in resolved.values() for idx in values})
        mapped_index = {idx: name for name, values in resolved.items() for idx in values}
        for ci, info in enumerate(clips):
            try:
                clip = _cache_video(info.path, Path(ds["decoded_cache"]), ds["frames_per_clip"])
            except Exception as exc:
                failures.append({"dataset":"ucf101", "model":model_name,"video":str(info.path),"error":str(exc)}); continue
            for seed in exp["seeds"]:
                for condition in exp["conditions"]:
                    try:
                        changed = perturb_clip(clip, condition, seed, exp.get("patch_grid",4))
                        if processor_kind == "torchvision":
                            x = processor(changed).unsqueeze(0).to(device)
                            with torch.inference_mode(): logits = model(x)[0]
                        else:
                            frames = [f.permute(1,2,0).numpy() for f in changed]
                            x = processor(images=frames, return_tensors="pt")["pixel_values"].to(device)
                            with torch.inference_mode(): logits = model(pixel_values=x).logits[0]
                        probs = logits.softmax(-1)
                        top1, top5 = _top_predictions(logits)
                        true_idx = resolved[info.class_name]
                        closed = logits[union]
                        closed_pred = union[int(closed.argmax())]
                        rows.append({"dataset":"ucf101","model":model_name,"video":str(info.path),"true_class":info.class_name,
                            "mapping_quality":class_map[info.class_name]["mapping_quality"],"seed":seed,"condition":condition,
                            "top1_correct":int(top1 in true_idx),"top5_correct":int(bool(set(top5)&set(true_idx))),
                            "closed_top1_correct":int(closed_pred in true_idx),"closed_top5_correct":int(bool(set(union[i] for i in closed.topk(min(5,len(union))).indices.tolist())&set(true_idx))),
                            "predicted_label":categories[top1],"p_true":float(probs[true_idx].sum()),"p_true_drop":None})
                    except Exception as exc:
                        failures.append({"dataset":"ucf101","model":model_name,"video":str(info.path),"condition":condition,"seed":seed,"error":str(exc)})
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    if not frame.empty:
        base=frame[frame.condition=="original"].groupby(["model","video"]).p_true.mean()
        frame["p_true_drop"]=[float(base.get((r.model,r.video),r.p_true)-r.p_true) for r in frame.itertuples()]
    pd.DataFrame(failures,columns=["dataset","model","video","clip","condition","seed","error"]).to_csv(out/"failures.csv",index=False)
    frame.to_csv(out/"ucf_predictions.csv",index=False)
    return frame


def _label_lookup(labels_file: Path, model_labels: list[str]):
    raw=json.loads(labels_file.read_text(encoding="utf-8"))
    # Official SSv2 files commonly map template text to integer IDs.
    if isinstance(raw, dict):
        pairs=list(raw.items())
        if pairs and all(str(key).isdigit() for key,_ in pairs) and not all(str(value).isdigit() for _,value in pairs):
            pairs=[(value,key) for key,value in pairs]
    else: pairs=[(x.get("template",x.get("label")),x.get("id")) for x in raw]
    exact={str(label):int(idx) for label,idx in pairs}
    dataset_norm={_normalize_ssv2_label(label) for label in exact}
    model_norm={_normalize_ssv2_label(s) for s in model_labels}
    errors=sorted(dataset_norm-model_norm)
    if errors: raise ValueError("SSv2 label(s) absent from model id2label: "+repr(errors))
    return exact, {label:i for i,label in enumerate(model_labels)}


def _ssv2_examples(config, pair_labels, cap):
    cfg=config["ssv2"]
    annotations=json.loads(Path(cfg["validation_annotations"]).read_text(encoding="utf-8"))
    rng=random.Random(cfg["selection_seed"])
    groups={label:[] for label in pair_labels}
    configured={_normalize_ssv2_label(label):label for label in pair_labels}
    for row in annotations:
        label=configured.get(_normalize_ssv2_label(row.get("template", "")))
        if label in groups: groups[label].append(row)
    selected=[]
    for label, candidates in groups.items():
        if not candidates: raise ValueError(f"No SSv2 validation examples for configured label {label!r}")
        rng.shuffle(candidates)
        selected.extend((label,row) for row in candidates[:cap or cfg.get("clips_per_label",25)])
    return selected


def _run_ssv2(config, cap, device, out):
    cfg=config["ssv2"]
    model, processor, model_labels=load_ssv2(cfg["model_id"],device)
    if len(model_labels) != 174:
        raise ValueError(f"SSv2 checkpoint exposes {len(model_labels)} labels; expected 174")
    canonical, resolved=_label_lookup(Path(cfg["labels_file"]),model_labels)
    pairs=[]
    for group in ("reversal_pairs","outcome_pairs"):
        for pair in cfg[group]:
            for label in pair:
                if label not in resolved:
                    raise ValueError(f"SSv2 configured label is not an exact model id2label string: {label!r}")
                if _normalize_ssv2_label(label) not in {_normalize_ssv2_label(x) for x in canonical}:
                    raise ValueError(f"SSv2 configured label is absent from supplied dataset labels: {label!r}")
            pairs.append((group,pair))
    labels=list(dict.fromkeys(label for _,pair in pairs for label in pair))
    examples=_ssv2_examples(config,labels,cap)
    pair_for={label:(group,pair) for group,pair in pairs for label in pair}
    rows=[]; cache=Path(cfg["decoded_cache"]); video_dir=Path(cfg["video_dir"])
    condition_map={"reversal_pairs":["original","shuffled","repeated","reversed"],
                   "outcome_pairs":["original","shuffled","repeated","first_half"]}
    for true_label,entry in examples:
        vid=str(entry.get("id",entry.get("video_id")))
        path=next((p for p in (video_dir/vid,video_dir/(vid+".webm"),video_dir/(vid+".mp4")) if p.is_file()),None)
        if path is None:
            rows.append({"dataset":"ssv2","video":vid,"true_label":true_label,"error":"video file missing"}); continue
        try: clip=_cache_video(path,cache,16)
        except Exception as exc:
            rows.append({"dataset":"ssv2","video":vid,"true_label":true_label,"error":str(exc)}); continue
        group,pair=pair_for[true_label]
        for condition in condition_map[group]:
            changed=perturb_clip(clip,condition,0,config["experiment"].get("patch_grid",4))
            frames=[f.permute(1,2,0).numpy() for f in changed]
            try:
                x=processor(images=frames,return_tensors="pt")["pixel_values"].to(device)
                with torch.inference_mode(): logits=model(pixel_values=x).logits[0]
                pi=[resolved[label] for label in pair]
                probabilities=logits.softmax(-1)
                pair_pred=pair[int(logits[pi].argmax())]
                pred=int(logits.argmax())
                rows.append({"dataset":"ssv2","model":"videomae_ssv2","video":vid,"pair_group":group,"pair":" || ".join(pair),
                    "true_label":true_label,"condition":condition,"predicted_label":model_labels[pred],"pair_predicted_label":pair_pred,
                    "pair_correct":int(pair_pred==true_label),"opposite_predicted":int(pair_pred==pair[1-pair.index(true_label)]),
                    "p_true":float(probabilities[resolved[true_label]])})
            except Exception as exc: rows.append({"dataset":"ssv2","model":"videomae_ssv2","video":vid,"true_label":true_label,"condition":condition,"error":str(exc)})
    frame=pd.DataFrame(rows)
    if not frame.empty and "p_true" in frame:
        baseline=frame[frame.condition=="original"].set_index("video").p_true
        frame["p_true_drop"]=[float(baseline.get(r.video,r.p_true)-r.p_true) if pd.notna(r.p_true) else np.nan for r in frame.itertuples()]
    frame.to_csv(out/"ssv2_predictions.csv",index=False)
    # Reversal flip rates: conditional on originally correct, unconditional, and baseline opposite.
    metrics=[]
    valid=frame[frame.get("error",pd.Series(index=frame.index,dtype=object)).isna()] if not frame.empty else frame
    for group,pair in pairs:
        if group!="reversal_pairs": continue
        for label in pair:
            sub=valid[(valid.true_label==label)]
            orig=sub[sub.condition=="original"].set_index("video")
            rev=sub[sub.condition=="reversed"].set_index("video")
            common=orig.index.intersection(rev.index)
            if not len(common): continue
            original_correct=orig.loc[common,"pair_correct"].astype(bool)
            flipped=rev.loc[common,"opposite_predicted"].astype(bool)
            metrics.append({"pair":" || ".join(pair),"true_label":label,"n_videos":len(common),
              "baseline_opposite_rate":float((orig.loc[common,"pair_predicted_label"]==pair[1-pair.index(label)]).mean()),"unconditional_reversal_flip_rate":float(flipped.mean()),
              "conditional_reversal_flip_rate":float(flipped[original_correct].mean()) if original_correct.any() else np.nan,
              "strict_paired_flip_rate":float((rev.loc[common,"pair_predicted_label"]==pair[1-pair.index(label)]).mean())})
    # Push/pull has a broad directional definition in addition to strict partner labels.
    push_cfg=cfg.get("push_pull_direction_group",{})
    broad_ids={direction:{resolved[label] for label in direction_labels}
               for direction,direction_labels in push_cfg.items()}
    for direction, labels_in_direction in push_cfg.items():
        opposite="right_to_left" if direction=="left_to_right" else "left_to_right"
        for label in labels_in_direction:
            sub=valid[valid.true_label==label]
            orig=sub[sub.condition=="original"].set_index("video")
            rev=sub[sub.condition=="reversed"].set_index("video")
            common=orig.index.intersection(rev.index)
            if not len(common): continue
            opposite_names={model_labels[i] for i in broad_ids[opposite]}
            orig_opposite=orig.loc[common,"predicted_label"].isin(opposite_names)
            rev_opposite=rev.loc[common,"predicted_label"].isin(opposite_names)
            strict_pair=next(pair for group,pair in pairs if group=="reversal_pairs" and label in pair)
            orig_correct=orig.loc[common,"pair_predicted_label"].eq(label)
            metrics.append({"pair":"push/pull broad direction","true_label":label,"n_videos":len(common),
                "baseline_opposite_rate":float(orig_opposite.mean()),
                "unconditional_reversal_flip_rate":float(rev_opposite.mean()),
                "conditional_reversal_flip_rate":float(rev_opposite[orig_correct].mean()) if orig_correct.any() else np.nan,
                "strict_paired_flip_rate":float(rev.loc[common,"pair_predicted_label"].eq(strict_pair[1-strict_pair.index(label)]).mean())})
    pd.DataFrame(metrics).to_csv(out/"ssv2_reversal_metrics.csv",index=False)
    if "error" in frame:
        existing=pd.read_csv(out/"failures.csv") if (out/"failures.csv").exists() else pd.DataFrame()
        ss_failures=frame[frame.error.notna()].copy()
        if not ss_failures.empty:
            ss_failures["model"]="videomae_ssv2"; ss_failures["clip"]=ss_failures["video"]
            pd.concat([existing,ss_failures],ignore_index=True,sort=False).to_csv(out/"failures.csv",index=False)
    del model
    if device.type=="cuda":torch.cuda.empty_cache()
    return frame


def _summarize(config,out,ucf,ss):
    tables=[]
    if not ucf.empty:
        grp=ucf.groupby(["model","condition"],as_index=False).agg(n_videos=("video","nunique"),top1=("top1_correct","mean"),top5=("top5_correct","mean"),closed_top1=("closed_top1_correct","mean"),closed_top5=("closed_top5_correct","mean"),mean_p_true_drop=("p_true_drop","mean"))
        grp.to_csv(out/"ucf_summary.csv",index=False); tables.append(grp.assign(dataset="ucf101"))
        ucf.groupby(["model","mapping_quality","condition"],as_index=False).agg(n_videos=("video","nunique"),top1=("top1_correct","mean"),top5=("top5_correct","mean"),closed_top1=("closed_top1_correct","mean"),closed_top5=("closed_top5_correct","mean"),mean_p_true_drop=("p_true_drop","mean")).to_csv(out/"ucf_summary_by_mapping_quality.csv",index=False)
        ci=pd.concat([video_bootstrap(ucf,metric,config["experiment"].get("bootstrap_resamples",1000),seed=2025+i)
                      for i,metric in enumerate(("top1_correct","top5_correct","closed_top1_correct","closed_top5_correct","p_true_drop"))],ignore_index=True)
        ci.to_csv(out/"ucf_video_bootstrap_ci.csv",index=False)
        paired_mcnemar(ucf).to_csv(out/"ucf_mcnemar_holm.csv",index=False)
        per=ucf.groupby(["model","true_class","mapping_quality","condition"],as_index=False).agg(accuracy=("top1_correct","mean"),p_true=("p_true","mean"))
        per.to_csv(out/"ucf_per_class.csv",index=False)
        for model, data in per.groupby("model"):
            piv=data.pivot(index="true_class",columns="condition",values="accuracy")
            if {"original","shuffled","patch_scrambled"}.issubset(piv.columns):
                fig,ax=plt.subplots(figsize=(7,6)); ax.scatter(piv.original-piv.shuffled,piv.original-piv.patch_scrambled)
                for cls,row in piv.iterrows():ax.annotate(cls,(row.original-row.shuffled,row.original-row.patch_scrambled),fontsize=6)
                ax.set(xlabel="Original − shuffled accuracy",ylabel="Original − patch-scrambled accuracy",title=f"V2 signal survival by class: {model}")
                fig.tight_layout();fig.savefig(out/f"motion_appearance_{model}.png",dpi=180);plt.close(fig)
    if not ss.empty:
        ss=ss[ss.get("error",pd.Series(index=ss.index,dtype=object)).isna()]
        if not ss.empty:
            summ=ss.groupby(["pair_group","pair","condition"],as_index=False).agg(n_videos=("video","nunique"),pair_accuracy=("pair_correct","mean"),mean_p_true_drop=("p_true_drop","mean"))
            summ.to_csv(out/"ssv2_pair_summary.csv",index=False)
            video_bootstrap(ss,"pair_correct",config["experiment"].get("bootstrap_resamples",1000),seed=2030,strata=None).to_csv(out/"ssv2_video_bootstrap_ci.csv",index=False)
            video_bootstrap(ss,"p_true_drop",config["experiment"].get("bootstrap_resamples",1000),seed=2031,strata=None).to_csv(out/"ssv2_probability_drop_ci.csv",index=False)
            paired_mcnemar(ss,"pair_correct").to_csv(out/"ssv2_mcnemar_holm.csv",index=False)
            rev=pd.read_csv(out/"ssv2_reversal_metrics.csv")
            if not rev.empty:
                plot=rev.groupby("pair",as_index=False).unconditional_reversal_flip_rate.mean()
                fig,ax=plt.subplots(figsize=(10,5));ax.bar(range(len(plot)),plot.unconditional_reversal_flip_rate);ax.set_xticks(range(len(plot)),plot.pair,rotation=75,ha="right",fontsize=7);ax.set_ylabel("Unconditional reversal flip rate");fig.tight_layout();fig.savefig(out/"ssv2_reversal_flip_rate.png",dpi=180);plt.close(fig)
    if tables: pd.concat(tables,ignore_index=True).to_csv(out/"summary.csv",index=False)


def run(config, max_videos_per_class=None, resume_ssv2=False):
    """Run v2 and save all outputs in its configured results directory."""
    out=Path(config["output_dir"]);out.mkdir(parents=True,exist_ok=True)
    device=_device(config["experiment"].get("device","auto"))
    ucf_path=out/"ucf_predictions.csv"
    if resume_ssv2:
        if not ucf_path.is_file():
            raise FileNotFoundError(f"Cannot resume SSv2: missing completed UCF predictions at {ucf_path}")
        ucf=pd.read_csv(ucf_path)
    else:
        ucf=_run_kinetics(config,max_videos_per_class,device,out)
    ss=_run_ssv2(config,max_videos_per_class,device,out)
    _summarize(config,out,ucf,ss)
    print(f"V2 results written to {out.resolve()}")
