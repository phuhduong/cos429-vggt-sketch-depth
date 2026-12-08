# AI-generated browser UI. All file access and inference happen on this host.
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sketch_depth.manifests import SPLITS, assign_splits, load_version, save_version, statistics, utc_id

st.set_page_config(page_title="Sketch Geometry Lab", page_icon="✏️", layout="wide")
st.title("Sketch Geometry Lab")
st.caption("VGGT · object-level curation · reproducible geometry experiments")
root = Path(st.sidebar.text_input("Data directory on host", os.environ.get("SKETCH_DATA_ROOT", "data")))
runs_root = Path(st.sidebar.text_input("Runs directory on host", os.environ.get("SKETCH_RUNS_ROOT", "runs")))
versions = sorted((root / "datasets").glob("*/version.json"))
if not versions:
    st.info("Create the first real 20-object dataset with the command below, then refresh.")
    st.code("sketch-depth pilot\nsketch-depth prepare data/datasets/pilot20-overfit-v1 --fetch")
    st.stop()
names = [p.parent.name for p in versions]
name = st.sidebar.selectbox("Dataset version", names, index=len(names) - 1)
version = root / "datasets" / name
try:
    rows, info = load_version(version)
except Exception as e:
    st.error(str(e))
    st.stop()
st.sidebar.caption(f"Version hash: {info['version_hash'][:12]}")
st.sidebar.caption(f"Purpose: {info['purpose']}")
if st.session_state.get("draft_base") != str(version):
    st.session_state.draft_base = str(version)
    st.session_state.draft = [dict(r) for r in rows]
    st.session_state.position = 0
    st.session_state.curate_object = rows[0]["object_id"]
draft = st.session_state.draft
curate, inspect, experiments, stats, evaluations = st.tabs(["Curate", "Inspect & compare", "Training runs", "Dataset statistics", "Evaluations"])


def show_map(value, mask=None):
    value = np.asarray(value)
    mask = np.isfinite(value) if mask is None else mask & np.isfinite(value)
    out = np.zeros(value.shape, np.float32)
    if mask.any():
        lo, hi = np.percentile(value[mask], [2, 98])
        out[mask] = np.clip((value[mask] - lo) / max(hi - lo, 1e-8), 0, 1)
    st.image(out, clamp=True, width="stretch")
    st.caption("Display contrast: 2nd–98th percentile. Use numerical scores to compare scale.")


with curate:
    st.subheader("Review objects and freeze a new version")
    st.caption("Labels apply to every view of an object. Changes stay in this draft until you save a new version.")
    counts = statistics(draft)["splits"]
    for col, split in zip(st.columns(4), SPLITS):
        col.metric(split.title(), counts.get(split, 0))
    ids = [r["object_id"] for r in draft]
    st.session_state.position = ids.index(st.session_state.curate_object)
    cprev, cnext, _ = st.columns([1, 1, 5])
    if cprev.button("← Previous", disabled=st.session_state.position == 0):
        st.session_state.position -= 1
        st.session_state.curate_object = ids[st.session_state.position]
    if cnext.button("Next →", disabled=st.session_state.position == len(draft) - 1):
        st.session_state.position += 1
        st.session_state.curate_object = ids[st.session_state.position]
    oid = st.selectbox("Object", ids, key="curate_object")
    pos = ids.index(oid)
    st.session_state.position = pos
    row = draft[pos]
    st.write(f"Source: {row['source_id']} · Categories: {row['category'] or 'unknown'}")
    cols = st.columns([2, 1])
    with cols[1]:
        label = st.radio("Membership", SPLITS, index=SPLITS.index(row["split"]), key=f"label_{name}_{oid}")
        notes = st.text_input("Review notes", row["notes"], key=f"notes_{name}_{oid}")
        if st.button("Apply label to draft", key=f"apply_{oid}"):
            row["split"], row["notes"] = label, notes
            st.toast(f"Recorded {label}; freeze the draft below to save its CSV.")
            st.rerun()
        if st.button("Fetch / index this object", key=f"fetch_{oid}"):
            from sketch_depth.source import fetch_object, prepare_object
            try:
                with st.spinner("Fetching selected public views and checking geometry…"):
                    fetch_object(root, row)
                    index = prepare_object(root, row)
                st.json(index["pair_checks"])
            except Exception as e:
                st.error(str(e))
    with cols[0]:
        try:
            from sketch_depth.data import preview_sample
            sample = preview_sample(root, row, size=518)
            st.image([sample["rgb"][0], sample["images"][0].permute(1, 2, 0).numpy()],
                     caption=["Rendered RGB", "Training sketch"], width=300)
        except (FileNotFoundError, KeyError, ValueError) as e:
            st.info(f"Preview unavailable: {e}. Fetch/index this object to load it.")
    with st.expander("Add any catalog object by Objaverse ID or G-Objaverse source ID"):
        query = st.text_input("Object ID or source ID, for example dictionary/instance")
        if st.button("Add to draft as excluded"):
            from sketch_depth.source import lookup_object
            try:
                found = lookup_object(root, query.strip())
            except Exception as e:
                st.error(str(e))
                found = None
            if found is None:
                st.error("Could not resolve that release object.")
            elif found["object_id"] in ids:
                st.info("This object is already in the draft.")
            else:
                draft.append({**found, "split": "excluded"})
                st.rerun()
    if st.button("Assign included objects 70 / 10 / 20 using saved seed"):
        try:
            st.session_state.draft = assign_splits(draft, info["seed"])
            # Clear membership widget state so reassignment is reflected accurately.
            for key in list(st.session_state):
                if key.startswith("label_"):
                    del st.session_state[key]
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    st.dataframe(pd.DataFrame(draft), hide_index=True, width="stretch")
    new_name = st.text_input("New immutable dataset version", f"{name}-review-v2", key=f"new_name_{name}")
    default_purpose = "pilot" if info["purpose"] == "overfit" and any(r["split"] in ("validation", "test") for r in draft) else info["purpose"]
    purpose = st.selectbox("Experiment purpose", ["overfit", "pilot", "heldout"], index=["overfit", "pilot", "heldout"].index(default_purpose))
    if st.button("Freeze draft → new CSV version", type="primary"):
        try:
            dest = save_version(root / "datasets", new_name, draft, parent=info["version_hash"], seed=info["seed"], purpose=purpose, metadata=info["metadata"])
            st.success(f"Saved {dest}. Select the new version in the sidebar after refreshing.")
        except Exception as e:
            st.error(str(e))
    st.download_button("Download frozen CSV", (version / "objects.csv").read_bytes(), f"{name}.csv", "text/csv")

with inspect:
    st.subheader("Inspect one object; compare two model configurations")
    inspect_id = st.selectbox("Object ID", [r["object_id"] for r in draft], key="inspect_object")
    target = next(r for r in draft if r["object_id"] == inspect_id)
    view_count = st.radio("Input views", list(range(1,min(4,len(target['views'].split(';')))+1)), horizontal=True)
    size = st.selectbox("Resolution", [518, 336, 224], help="Use the same resolution for both models and evaluation.")
    sample = None
    try:
        from sketch_depth.data import preview_sample
        sample = preview_sample(root, target, size=size, views=view_count)
        c1, c2, c3 = st.columns(3)
        c1.image(sample["rgb"][0], caption="Reference RGB / view A", width="stretch")
        c2.image(sample["images"][0].permute(1, 2, 0).numpy(), caption="Sketch / view A", width="stretch")
        with c3:
            st.caption("Ground-truth camera-axis depth")
            show_map(sample["reference_depth"][0], sample["point_masks"][0].numpy())
        if view_count > 1:
            st.image([sample["images"][i].permute(1, 2, 0).numpy() for i in range(1,view_count)],
                     caption=[f"Sketch / view {'ABCD'[i]}" for i in range(1,view_count)],width=250)
        with st.expander("Pair geometry checks and renderer metadata"):
            st.json(json.loads((root / "index" / f"{inspect_id}.json").read_text()))
    except Exception as e:
        st.info(f"Prepare this object to preview it: {e}")
    configurations = []
    checkpoints = ["pretrained"] + [str(p) for p in sorted(runs_root.glob("*/*.pt")) if p.name in ("best.pt", "last.pt")]
    for i, col in enumerate(st.columns(2)):
        with col:
            enabled = st.checkbox(f"Run model {i + 1}", value=True)
            chosen = st.selectbox("Checkpoint", checkpoints, key=f"ckpt_{i}")
            custom = st.text_input("Override checkpoint path (optional)", key=f"custom_{i}")
            configurations.append((enabled, custom or chosen))
    device_name = st.selectbox("Inference device", ["auto", "cpu", "mps", "cuda"])
    oracle = st.checkbox("Diagnostic: use ground-truth intrinsics for depth unprojection", value=False)
    if st.button("Run selected models", type="primary", disabled=sample is None):
        from sketch_depth.model import load_model, device_for
        from sketch_depth.evaluate import predict, score_sample
        import torch
        results = []
        for enabled, weights in configurations:
            if not enabled:
                continue
            try:
                with st.spinner(f"Running {weights} on this host…"):
                    device = device_for(device_name)
                    model = load_model(weights, device)
                    pred = predict(model, sample, device)
                    scores = []
                    for source in ("depth", "point"):
                        for protocol in ("median", "known_distance"):
                            try:
                                scores.append(score_sample(pred, sample, protocol, source, oracle))
                            except ValueError as e:
                                scores.append({"source": source, "protocol": protocol, "error": str(e)})
                    results.append({"weights": weights, "pred": pred, "scores": scores})
                    del model
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    elif device.type == "mps":
                        torch.mps.empty_cache()
            except Exception as e:
                st.error(f"{weights}: {e}")
        st.session_state.comparison = {"object": inspect_id, "views": view_count, "size": size, "results": results}
    comparison = st.session_state.get("comparison")
    if comparison:
        st.caption(f"Saved comparison: {comparison['object']}, {comparison['views']} view(s), {comparison['size']}px")
        cols = st.columns(max(len(comparison["results"]), 1))
        for col, result in zip(cols, comparison["results"]):
            with col:
                st.write(result["weights"])
                show_map(result["pred"]["depth"][0, ..., 0])
                st.dataframe(pd.DataFrame(result["scores"]), hide_index=True)
                points = result["pred"]["world_points"][0].reshape(-1, 3)[::64]
                st.caption("Raw point head (sampled points, first-camera frame)")
                # Simple spatial projection without another plotting dependency.
                st.vega_lite_chart(pd.DataFrame(points, columns=["x", "y", "z"]),
                                  {"mark": {"type": "point", "size": 8}, "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "z", "type": "quantitative"}, "color": {"field": "y", "type": "quantitative"}}})
                st.caption("XZ projection; color encodes Y.")

with experiments:
    st.subheader("Configure training")
    mode = st.selectbox("Supervision", ["depth", "point", "joint"])
    selectors = st.text_input("Trainable parameter/module patterns (comma separated)", "", help="Empty uses the selected head(s). Example: depth_head.*,aggregator.frame_blocks.23.*")
    initial = st.text_input("Initial model or parent checkpoint", "pretrained")
    epochs = st.number_input("Epochs", min_value=1, value=100)
    lr = st.number_input("Learning rate", min_value=0.00000001, value=0.00001, format="%.8f")
    wbmode = st.selectbox("Weights & Biases", ["disabled", "offline", "online"])
    wbentity = st.text_input("W&B entity / team (optional)")
    config = {"root": str(root), "dataset": str(version), "runs": str(runs_root), "mode": mode,
              "trainable": [p.strip() for p in selectors.split(",") if p.strip()] or None,
              "init": initial, "epochs": epochs, "lr": lr, "size": 518, "views": "mixed",
              "device": "auto", "wandb_mode": wbmode, "wandb_entity": wbentity or None}
    st.download_button("Download training config", json.dumps(config, indent=2), f"{mode}.json", "application/json")
    st.code(f"sketch-depth train /path/to/{mode}.json")
    st.caption("Run training in a terminal on this host so it survives browser refreshes. W&B setup and AWS transfer instructions are in docs/pipeline.md.")
    run_files = sorted(runs_root.glob("*/run.json"), reverse=True)
    if run_files:
        records = [json.loads(p.read_text()) for p in run_files]
        st.dataframe(pd.DataFrame([{ "run": r["run_id"], "mode": r["config"]["mode"], "status": r["status"],
                                    "dataset": r["dataset"]["name"], "trainable_parameters": r["trainable_parameters"],
                                    "parent": r["parent_checkpoint"]} for r in records]), hide_index=True)
        chosen_run = st.selectbox("Inspect run", [p.parent.name for p in run_files])
        metrics_path = runs_root / chosen_run / "metrics.jsonl"
        if metrics_path.exists():
            metrics = pd.DataFrame([json.loads(line) for line in metrics_path.read_text().splitlines()])
            if "train/loss" in metrics:
                st.line_chart(metrics.dropna(subset=["train/loss"]).set_index("step")[["train/loss"]])
        st.json(json.loads((runs_root / chosen_run / "run.json").read_text()))

with stats:
    st.subheader("Compare dataset composition")
    st.caption("Checkboxes select independently versioned datasets. Categories describe objects, not human demographics.")
    for v in versions:
        if st.checkbox(v.parent.name, value=v.parent == version, key=f"stats_{v.parent.name}"):
            members, _ = load_version(v.parent)
            result = statistics(members)
            st.write(v.parent.name)
            st.json({k: val for k, val in result.items() if k != "categories_included"})
            if result["categories_included"]:
                st.bar_chart(pd.Series(result["categories_included"], name="Objects"))
            st.dataframe(pd.crosstab(pd.Series([r["split"] for r in members], name="split"),
                                    pd.Series([r["category"] or "unknown" for r in members], name="category combination")))

with evaluations:
    st.subheader("Worst-performing outputs")
    st.code(f"sketch-depth eval {version} --root {root} --weights pretrained --out {runs_root}/baseline-eval --k 10")
    report_paths = sorted(runs_root.glob("**/report.json"))
    if not report_paths:
        st.info("No evaluations yet. The overfit-only dataset has no test split; create a split dataset for evaluation.")
    else:
        chosen_report = st.selectbox("Evaluation report", [str(p) for p in report_paths])
        report = json.loads(Path(chosen_report).read_text())
        st.caption(f"Input: {report.get('input_mode', 'sketch')} · Device: {report.get('device', 'not recorded')} · Resolution: {report['size']}px")
        st.caption(report["scale_note"])
        if report.get("timings"):
            times = pd.DataFrame(report["timings"])
            runtime = times.groupby("views")["seconds"].agg(["count", "mean", "median", "max"])
            st.caption("Inference seconds per object, including output transfer to CPU")
            st.dataframe(runtime)
        st.dataframe(pd.DataFrame(report["summary"]).T, column_config={
            "absrel": st.column_config.NumberColumn("Depth AbsRel (fraction)", format="%.4f"),
            "rmse_render_units": st.column_config.NumberColumn("Depth RMSE (render units)", format="%.4f"),
            "point_l2_render_units": st.column_config.NumberColumn("Point L2 (render units)", format="%.4f")})
        if report.get("reference_baselines"):
            flat = np.mean([r["constant_median_depth_absrel"] for r in report["reference_baselines"]])
            st.caption(f"Oracle constant-depth baseline: AbsRel {flat:.4f} (same foreground mask, depth fixed to its reference median).")
        group = st.selectbox("Geometry / scale protocol / input views", list(report["worst"]))
        st.dataframe(pd.DataFrame(report["worst"][group]), hide_index=True)
        if report["worst"][group]:
            worst_row = st.selectbox("Inspect failure", report["worst"][group], format_func=lambda r: r["object_id"])
            artifact = Path(chosen_report).parent / "outputs" / f"{worst_row['object_id']}_{worst_row['views']}view.npz"
            if artifact.exists():
                with np.load(artifact) as saved:
                    a, b, c = st.columns(3)
                    displayed = saved["input_image"] if "input_image" in saved else saved["sketch"]
                    a.image(displayed.transpose(1, 2, 0), caption=f"Input {report.get('input_mode', 'sketch')}", width="stretch")
                    with b:
                        st.caption("Reference depth")
                        show_map(saved["reference_depth"], saved["mask"])
                    with c:
                        point_source=worst_row.get("source")=="point"
                        st.caption("Predicted point-head Z" if point_source else "Predicted depth")
                        show_map(saved["predicted_points"][...,2] if point_source else saved["predicted_depth"], saved["mask"])
                figures=Path(chosen_report).parent.parent/"figures"
                cases=figures/"worst-cases.json"
                if cases.exists() and worst_row.get("source")=="depth" and worst_row.get("protocol")=="median":
                    matching=[r for r in json.loads(cases.read_text()) if r["input_mode"]==report.get("input_mode")
                              and r["views"]==worst_row["views"] and r["object_id"]==worst_row["object_id"]]
                    if matching:
                        case=matching[0]
                        st.subheader(f"Worst case: {case['input_mode']} / {case['views']} view(s)")
                        st.caption(f"Object {case['object_id']} · Mean foreground depth error {case['absrel']*100:.2f}% · Median scale alignment")
                        st.image(str(figures/case["figure"]),width="stretch")
                        st.caption("Depth panels share the reference depth range. Error colors clip at the 99th percentile; numerical errors are unclipped.")
