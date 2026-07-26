"""
Train the gesture MLP on recorded videos.

Pipeline: load videos -> preprocess -> features -> windows -> PCA -> mlfw MLP.
Saves mlp_m6_gesture.npz + mlp_m6_norm.npz (or custom --model-prefix).
"""
# final_project/src/train.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from mlfw.metrics import accuracy, f1_score, confusion_matrix as cm_metric
from mlfw.model import MLPAdapter as MLP
from mlfw.optimizers import Adam, GradientDescent, Momentum
from mlfw.pca import PCA
from mlfw.visualization import (
    plot_all_training_curves,
    plot_confusion_matrix,
    save_history,
)

from final_project.src.data_loader import (
    discover_video_specs,
    create_and_annotate_dataframe_from_video,
    DEFAULT_VAL_STEMS,
)
from final_project.src.feature_selection import build_compact_features
from final_project.src.label_mapping import EXAM_LABELS, MODEL_LABELS
from final_project.src.preprocess import preprocess_pipeline
from final_project.src.windowing import build_dataset, downsample_idle, balance_classes


def load_debug_frames_csv(csv_path: Path, fps: int = 30):
    """Reload a previously saved feature CSV and rebuild a 30 FPS time index."""
    df = pd.read_csv(csv_path)
    df.index = pd.to_timedelta(np.arange(len(df)) * (1000.0 / fps), unit="ms")
    df.index.name = "time"
    return df


def load_or_process_videos(video_specs, debug_dir: Path, reuse_debug_csv: bool):
    """Load each video (or its cached *_frames.csv), preprocess, and save features."""
    processed = []
    for video_spec in video_specs:
        stem = Path(video_spec.video_path).stem
        out_csv = debug_dir / f"{stem}_frames.csv"

        if reuse_debug_csv and out_csv.exists():
            print(f"  [cache] {out_csv.name}")
            df = load_debug_frames_csv(out_csv)
        else:
            print(f"  [video] {Path(video_spec.video_path).name}")
            df = create_and_annotate_dataframe_from_video(
                video_spec.video_path,
                video_spec.annotation_path,
                flip_image=video_spec.flip_image,
            )
            df["person_id"] = video_spec.person_id
            df = preprocess_pipeline(df, target_fps=30)
            df = build_compact_features(df)
            df.to_csv(out_csv, index=False)

        processed.append(df)
    return processed


def compute_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Balanced class weights: w_c = N / (n_classes * count_c). Absent classes get 0."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    weights = np.zeros(n_classes, dtype=np.float64)
    nonzero = counts > 0
    weights[nonzero] = len(y) / (n_classes * counts[nonzero])
    return weights


def weighted_backward(model: MLP, y: np.ndarray, class_weights=None, l2: float = 0.0):
    """
    Softmax-cross-entropy backprop with optional class weights and L2.
    Same as (proba - onehot)/N, but scales samples by class weight when given.
    """
    proba = model._last_proba
    n = len(y)
    grad = proba.copy()
    grad[np.arange(n), y] -= 1.0

    if class_weights is not None:
        w = class_weights[y]
        grad = grad * w[:, None]
        grad = grad / max(float(w.sum()), 1e-8)
    else:
        grad = grad / n

    model._backward(grad)

    dW1 = model.layers[0].grads[0].copy()
    db1 = model.layers[0].grads[1].copy()
    dW2 = model.layers[2].grads[0].copy()
    db2 = model.layers[2].grads[1].copy()

    if l2 > 0.0:
        dW1 = dW1 + l2 * model.W1
        dW2 = dW2 + l2 * model.W2

    return dW1, db1, dW2, db2


def train_loop(
    model: MLP,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    optimizer,
    epochs: int = 45,
    batch: int = 32,
    seed: int = 0,
    patience: int = 8,
    monitor: str = "val_f1",
    class_weights=None,
    l2: float = 0.0,
):
    rng = np.random.default_rng(seed)

    best_metric = -1.0
    best_val_loss = np.inf
    best_epoch = 0
    wait = 0

    best_state = {
        "W1": model.W1.copy(),
        "b1": model.b1.copy(),
        "W2": model.W2.copy(),
        "b2": model.b2.copy(),
    }

    # Keys match mlfw.visualization.plot_all_training_curves (accuracy, not acc)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "train_f1": [],
        "val_f1": [],
    }

    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(Xtr))
        Xs, ys = Xtr[idx], ytr[idx]

        for i in range(0, len(Xs), batch):
            xb = Xs[i : i + batch]
            yb = ys[i : i + batch]

            model.forward(xb)
            dW1, db1, dW2, db2 = weighted_backward(
                model, yb, class_weights=class_weights, l2=l2
            )
            # write grads onto layers, then step optimizer
            model.layers[0].grads[0][...] = dW1
            model.layers[0].grads[1][...] = db1
            model.layers[2].grads[0][...] = dW2
            model.layers[2].grads[1][...] = db2
            optimizer.step(model.parameters(), model._collect_grads())

        pred_tr, ptr = model.predict(Xtr)
        pred_va, pva = model.predict(Xva)

        tr_acc = accuracy(ytr, pred_tr)
        va_acc = accuracy(yva, pred_va)
        tr_loss = model.loss(ytr, ptr)
        va_loss = model.loss(yva, pva)
        tr_f1 = f1_score(ytr, pred_tr, average="macro")
        va_f1 = f1_score(yva, pred_va, average="macro")

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_accuracy"].append(va_acc)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)

        print(
            f"epoch {ep:02d} | "
            f"train_acc={tr_acc:.3f} | val_acc={va_acc:.3f} | "
            f"train_loss={tr_loss:.3f} | val_loss={va_loss:.3f} | "
            f"val_f1={va_f1:.3f}"
        )

        current = va_f1 if monitor == "val_f1" else va_acc
        improved = current > best_metric or (current == best_metric and va_loss < best_val_loss)

        if improved:
            best_metric = current
            best_val_loss = va_loss
            best_epoch = ep
            wait = 0
            best_state["W1"] = model.W1.copy()
            best_state["b1"] = model.b1.copy()
            best_state["W2"] = model.W2.copy()
            best_state["b2"] = model.b2.copy()
        else:
            wait += 1

        if wait >= patience:
            print(f"\nEarly stopping at epoch {ep}. Best epoch was {best_epoch}.")
            break

    model.W1 = best_state["W1"]
    model.b1 = best_state["b1"]
    model.W2 = best_state["W2"]
    model.b2 = best_state["b2"]

    print(
        f"\nRestored best model from epoch {best_epoch} "
        f"(best {monitor}={best_metric:.3f}, val_loss={best_val_loss:.3f})"
    )
    return model, history


def parse_args():
    parser = argparse.ArgumentParser(description="Train gesture MLP on video annotations.")
    parser.add_argument("--optimizer", default="adam", choices=("gd", "momentum", "adam"))
    parser.add_argument("--pca-components", type=int, default=0, help="0 disables PCA")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--causal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use per-frame causal windows (smaller input; but short windows lose gesture shape)",
    )
    parser.add_argument(
        "--window-frames",
        type=int,
        default=4,
        help="Number of frames per causal window",
    )
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--monitor",
        default="val_f1",
        choices=("val_f1", "val_acc"),
        help="Early-stopping metric (val_f1 is better for imbalanced classes)",
    )
    parser.add_argument(
        "--balance",
        default="none",
        choices=("oversample", "downsample_only", "none"),
        help="Class balancing strategy (default none: rely on class-weighted loss)",
    )
    parser.add_argument(
        "--class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use balanced class-weighted loss",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=1e-4,
        help="L2 weight decay to reduce overfitting (0 disables)",
    )
    parser.add_argument(
        "--max-idle-ratio",
        type=float,
        default=1.0,
        help="Max idle windows as a multiple of total non-idle windows",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Directory for training history CSV/plots (default: models/training_runs/latest)",
    )
    parser.add_argument(
        "--reuse-debug-csv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse data/debug_frames/*_frames.csv when present (much faster)",
    )
    parser.add_argument(
        "--save-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write mlp_gesture.npz / mlp_norm.npz (disable for comparison-only runs)",
    )
    parser.add_argument(
        "--model-prefix",
        default="mlp_m6",
        help="Filename prefix for saved weights (default mlp_m6 -> mlp_m6_gesture.npz)",
    )
    return parser.parse_args()


MANDATORY_LABELS = set(MODEL_LABELS)


def map_optional_to_idle(dfs: list) -> list:
    """Keep model labels; fold unused optional gestures into idle."""
    out = []
    for df in dfs:
        x = df.copy()
        if "ground_truth" in x.columns:
            gt = x["ground_truth"].astype(str)
            x["ground_truth"] = gt.where(gt.isin(MANDATORY_LABELS), "idle")
        out.append(x)
    return out


def main():
    args = parse_args()

    base = Path(__file__).resolve().parents[1]
    data_root = (base / "data") if (base / "data").exists() else (base.parent / "data")
    debug_dir = data_root / "debug_frames"
    debug_dir.mkdir(exist_ok=True)

    train_videos = discover_video_specs(data_root, split="train")
    val_videos = discover_video_specs(data_root, split="val")

    if not train_videos:
        raise RuntimeError("No training videos found. Check data/ folders for mp4 + annotation pairs.")
    if not val_videos:
        raise RuntimeError("No validation videos found. Check DEFAULT_VAL_STEMS in data_loader.py.")

    print(f"Validation hold-outs: {len(DEFAULT_VAL_STEMS)} videos (mandatory + pinch)")
    print(f"Training videos ({len(train_videos)}):")
    for spec in train_videos:
        print(f"  - {Path(spec.video_path).name}")
    print(f"Validation videos ({len(val_videos)}):")
    for spec in val_videos:
        print(f"  - {Path(spec.video_path).name}")

    print("\nLoading train set:")
    train_processed = load_or_process_videos(
        train_videos, debug_dir, reuse_debug_csv=args.reuse_debug_csv
    )
    print("Loading val set:")
    val_processed = load_or_process_videos(
        val_videos, debug_dir, reuse_debug_csv=args.reuse_debug_csv
    )

    print("Unused optional labels remapped to idle (pin kept)")
    train_processed = map_optional_to_idle(train_processed)
    val_processed = map_optional_to_idle(val_processed)

    label_names = list(EXAM_LABELS)
    n_classes = len(label_names)

    Xtr, ytr, feat_cols = build_dataset(
        train_processed,
        fps=30,
        win_s=0.8,
        hop_s=0.1,
        majority=0.6,
        causal=args.causal,
        win_frames=args.window_frames,
    )
    Xva, yva, _ = build_dataset(
        val_processed,
        fps=30,
        win_s=0.8,
        hop_s=0.1,
        majority=0.6,
        feature_cols=feat_cols,
        causal=args.causal,
        win_frames=args.window_frames,
    )

    # Drop any accidental class indices beyond n_classes (should not happen)
    ytr = np.clip(ytr, 0, n_classes - 1)
    yva = np.clip(yva, 0, n_classes - 1)

    print("raw train counts:", dict(zip(label_names, np.bincount(ytr, minlength=n_classes))))
    print("raw val counts:  ", dict(zip(label_names, np.bincount(yva, minlength=n_classes))))

    if args.balance == "oversample":
        Xtr, ytr = balance_classes(
            Xtr, ytr,
            n_classes=n_classes,
            idle_idx=0,
            max_idle_ratio=args.max_idle_ratio,
            seed=42,
        )
    elif args.balance == "downsample_only":
        Xtr, ytr = downsample_idle(
            Xtr, ytr, idle_idx=0, max_idle_ratio=args.max_idle_ratio, seed=42
        )

    print(
        f"balanced train counts ({args.balance}):",
        dict(zip(label_names, np.bincount(ytr, minlength=n_classes))),
    )
    print("Xtr:", Xtr.shape, "Xva:", Xva.shape)

    class_weights = None
    if args.class_weights:
        class_weights = compute_class_weights(ytr, n_classes)
        print(
            "class weights:",
            {label_names[i]: round(float(w), 3) for i, w in enumerate(class_weights)},
        )

    pca = None
    if args.pca_components > 0:
        n_comp = min(args.pca_components, Xtr.shape[1])
        pca = PCA(n_comp).fit(Xtr)
        Xtr = pca.transform(Xtr)
        Xva = pca.transform(Xva)
        print(
            f"PCA: {n_comp} components, "
            f"explained variance={pca.explained_variance_ratio_.sum():.3f}"
        )

    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-8
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std

    print("NaN in Xtr:", np.isnan(Xtr).sum(), "Inf in Xtr:", np.isinf(Xtr).sum())
    print("NaN in Xva:", np.isnan(Xva).sum(), "Inf in Xva:", np.isinf(Xva).sum())

    model = MLP(
        in_dim=Xtr.shape[1],
        hidden_dim=args.hidden_dim,
        out_dim=n_classes,
        seed=args.seed,
    )

    name = args.optimizer.lower()
    if name == "gd":
        optimizer = GradientDescent(lr=args.lr)
    elif name == "momentum":
        optimizer = Momentum(lr=args.lr)
    elif name == "adam":
        optimizer = Adam(lr=args.lr)
    else:
        raise ValueError(f"Unknown optimizer: {name!r}")

    model, history = train_loop(
        model,
        Xtr,
        ytr,
        Xva,
        yva,
        optimizer=optimizer,
        epochs=args.epochs,
        batch=args.batch,
        seed=args.seed,
        patience=args.patience,
        monitor=args.monitor,
        class_weights=class_weights,
        l2=args.l2,
    )

    pred_va, _ = model.predict(Xva)
    cm = cm_metric(yva, pred_va, n_classes)
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(cm)

    print("\nPer-class validation accuracy:")
    per_class_acc = cm.diagonal() / np.maximum(1, cm.sum(axis=1))
    for i, acc in enumerate(per_class_acc):
        print(f"{label_names[i]:>12s}: {acc:.3f} (n={cm.sum(axis=1)[i]})")

    best_val_f1 = max(history["val_f1"]) if history["val_f1"] else 0.0
    print(f"\nBest val_f1 during training: {best_val_f1:.3f}")

    model_dir = base / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    run_dir = Path(args.run_dir) if args.run_dir else model_dir / "training_runs" / "latest"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_name = f"gesture_{args.optimizer}"
    if args.pca_components > 0:
        model_name += f"_pca{args.pca_components}"

    save_history(history, run_dir, model_name=model_name)
    plot_all_training_curves(history, run_dir, model_name=model_name)
    plot_confusion_matrix(
        yva,
        pred_va,
        class_names=label_names,
        output_path=run_dir / f"{model_name}_confusion_matrix.png",
    )
    np.save(run_dir / f"{model_name}_confusion_matrix.npy", cm)

    if args.save_model:
        prefix = args.model_prefix
        norm_path = model_dir / f"{prefix}_norm.npz"
        model_path = model_dir / f"{prefix}_gesture.npz"

        norm_kwargs = {
            "mean": mean,
            "std": std,
            "feature_cols": np.array(feat_cols, dtype=object),
            "optimizer_name": np.array(args.optimizer),
            "causal": np.array(bool(args.causal)),
            "win_frames": np.array(int(args.window_frames)),
            "mandatory_only": np.array(True),
        }
        if pca is not None:
            norm_kwargs["pca_mean"] = pca.mean_
            norm_kwargs["pca_components"] = pca.components_
            norm_kwargs["pca_n_components"] = np.array(pca.n_components)

        np.savez(norm_path, **norm_kwargs)
        model.save(
            str(model_path),
            meta={
                "feat_dim": Xtr.shape[1],
                "optimizer": args.optimizer,
                "mandatory_only": True,
            },
        )
        print(f"\nsaved model: {model_path}")
        print(f"saved norm : {norm_path}")
    else:
        print("\n(--no-save-model) skipped writing model files")

    print(f"saved run  : {run_dir}")


if __name__ == "__main__":
    main()
