"""Figures and tables for the Part B report (mode "analyze"). Part A's analyze.py, rewritten for B.

Each function receives the config module as `cfg` (ANALYSES and ENCODERS come from the run's config file).
Each entry of `analyses` in the config is one function below. Outputs go to results/figures/
(PNG + a CSV/Markdown with the numbers behind every figure, so no claim rests on a picture).

  tau_curves     B1  val k-NN vs tau (NT-Xent, NT-Logistic) and vs m (triplet), proxy setting
  table          B1  test k-NN / linear probe on Tiny-ImageNet and CIFAR-100, every loss + Part A's DAE,
                     with alignment, uniformity and the per-dimension std of z_hat (collapse check)
  align_uniform  B1  alignment vs uniformity of every run
  batch_size     B1  batch 64 vs 256 per loss: which loss loses most with fewer negatives?
  hard_negatives B1  how much of the push each loss puts on the hardest negatives (and how tau changes it)
  heatmap        B2  single augmentations and pairs, val k-NN (SimCLR Fig. 5)
  aug_examples   B2  what each augmentation and each recipe does to a few images
  recipe         B2  SimCLR default recipe vs our best recipe, full setting, Tiny-ImageNet and CIFAR-100
  invariance     B2  what each encoder learned to ignore: similarity of h(x) and h(aug(x)) per augmentation
  tsne           extra  t-SNE of validation features, 10 classes, per encoder
  retrieval      extra  nearest-neighbour retrieval grid
"""
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytorch_lightning as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config  # noqa: E402
from augmentations import SIMCLR_DEFAULT, VIEW_AUGMENTATIONS, contrastive_view, normalize, to_float  # noqa: E402
from evaluation import extract_features  # noqa: E402
from losses import LOSSES, negative_weights, pair_similarities  # noqa: E402
from model import SimCLR, load_encoder  # noqa: E402

# Fixed categorical order. Colour follows the model, never its rank; every series also gets its own marker.
STYLE = {
    "nt_xent": ("#2a78d6", "o", "NT-Xent"),
    "nt_logistic": ("#eb6834", "s", "NT-Logistic"),
    "triplet": ("#1baf7a", "^", "Margin triplet"),
    "best": ("#6250d6", "P", "Best recipe"),
    "dae": ("#eda100", "D", "DAE (Part A)"),
    "supervised": ("#e87ba4", "v", "Supervised (Part A)"),
    "random": ("#8a8985", "X", "Random init"),
    "pixels": ("#b0aea8", "*", "Raw pixels"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DATASET_NAMES = {"tiny_imagenet": "Tiny-ImageNet", "cifar100": "CIFAR-100 (transfer)"}
AUG_NAMES = {"crop": "Crop+flip", "color": "Colour jitter", "gray": "Grayscale", "blur": "Blur", "cutout": "Cutout"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6,
})


def style(tag):
    return STYLE.get(tag, ("#6250d6", "P", tag))


def fig_dir(cfg):
    d = os.path.join(cfg.RESULTS_DIR, "figures")
    os.makedirs(d, exist_ok=True)
    return d


def _save(fig, cfg, name):
    path = os.path.join(fig_dir(cfg), name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def _write_csv(df, cfg, name):
    path = os.path.join(fig_dir(cfg), name)
    df.to_csv(path, index=False)
    print(f"  wrote {path}")


def _runs(cfg, prefix=None):
    """results/pretrain_runs.csv, optionally only the runs whose name starts with prefix."""
    df = pd.read_csv(os.path.join(cfg.RESULTS_DIR, "pretrain_runs.csv"))
    df = df.drop_duplicates("run_name", keep="last")
    return df if prefix is None else df[df.run_name.str.startswith(prefix)].copy()


def _full_runs(cfg):
    """The full-setting runs (pretrain_<loss>, pretrain_best), indexed by tag."""
    df = _runs(cfg)
    df = df[df.run_name.isin([f"pretrain_{t}" for t in (*LOSSES, "best")])].copy()
    df["tag"] = df.run_name.str.replace("pretrain_", "", regex=False)
    return df.set_index("tag")


def _protocol(cfg):
    """Part B's results/protocol.csv plus Part A's rows for the reference models (only on h)."""
    frames = [pd.read_csv(os.path.join(cfg.RESULTS_DIR, "protocol.csv"))]
    if cfg.PART_A_RESULTS and os.path.exists(cfg.PART_A_RESULTS):
        a = pd.read_csv(cfg.PART_A_RESULTS)
        frames.append(a[a.tag.isin(["dae", "supervised", "random", "pixels"])])
    df = pd.concat(frames, ignore_index=True)
    df = df[~df.tag.str.contains("@") & df.protocol.isin(["knn", "linear_probe"])]
    return df.drop_duplicates(["tag", "dataset", "protocol", "label_fraction"], keep="first")


def _best_loss(cfg):
    full = _full_runs(cfg)
    full = full[full.index.isin(LOSSES)]
    return full.val_knn_top1.idxmax() if not full.empty else "nt_xent"


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tagged_encoders(cfg):
    """cfg.ENCODERS: {tag: path | 'random' | 'pixels'} -> {tag: encoder on device, eval mode}.
    A missing file (for example Part A's DAE on a fresh Colab clone) is skipped with a note."""
    out = {}
    for tag, path in cfg.ENCODERS.items():
        if path not in ("random", "pixels", None) and not os.path.exists(path):
            print(f"  {tag}: {path} not found, skipped")
            continue
        pl.seed_everything(cfg.SEED, verbose=False)
        out[tag] = load_encoder(path, cfg.LATENT_DIM).to(_device()).eval()
    return out


def _dm(cfg, dataset="tiny_imagenet"):
    from train import make_datamodule
    return make_datamodule(dataset, batch_size=256)


def _val_subset(cfg, dm, n):
    idx = torch.randperm(len(dm.val_x), generator=torch.Generator().manual_seed(cfg.SEED))[:n]
    return dm.val_x[idx], dm.val_y[idx]


def _class_words(names, data_dir="dataset/"):
    """WordNet ids -> readable names, from words.txt in the Tiny-ImageNet zip (first synonym only)."""
    import zipfile
    zpath = os.path.join(data_dir, "tiny-imagenet-200.zip")
    try:
        with zipfile.ZipFile(zpath) as z:
            lines = z.read("tiny-imagenet-200/words.txt").decode().splitlines()
    except (OSError, KeyError):
        return list(names)
    table = dict(line.split("\t", 1) for line in lines if "\t" in line)
    return [table.get(n, n).split(",")[0].strip() for n in names]


# --------------------------------------------------------------------------------------
# B1: the one number each loss tunes
# --------------------------------------------------------------------------------------
def tau_curves(cfg, ctx):
    t = _runs(cfg, "sweep_temperature/")
    if t.empty:
        print("  no sweep_temperature runs yet")
        return
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), sharex="col")
    taus = sorted(t.temperature[t["loss"] != "triplet"].unique())
    for loss in ("nt_xent", "nt_logistic"):
        g = t[t["loss"] == loss].sort_values("temperature")
        color, marker, label = style(loss)
        for ax, y in ((axes[0, 0], 100 * g.val_knn_top1), (axes[1, 0], g.z_std / g.z_std_ref)):
            ax.plot(g.temperature, y, color=color, marker=marker, label=label, markeredgecolor="white")
    g = t[t["loss"] == "triplet"].sort_values("margin")
    color, marker, label = style("triplet")
    for ax, y in ((axes[0, 1], 100 * g.val_knn_top1), (axes[1, 1], g.z_std / g.z_std_ref)):
        ax.plot(g.margin, y, color=color, marker=marker, label=label, markeredgecolor="white")
    axes[0, 0].set(xscale="log", ylabel="Val k-NN top-1 (%)", title="NT-Xent and NT-Logistic: τ")
    axes[0, 1].set(ylabel="Val k-NN top-1 (%)", title="Margin triplet: m")
    axes[1, 0].set(xlabel="temperature τ", ylabel="std of ẑ per dim / (1/√D)")
    axes[1, 1].set(xlabel="margin m", ylabel="std of ẑ per dim / (1/√D)")
    axes[1, 0].set_xticks(taus, [f"{v:g}" for v in taus])
    axes[1, 0].minorticks_off()
    for ax in axes[1]:
        ax.axhline(1, color=MUTED, lw=0.8, ls=":")
        ax.set_ylim(0, 1.1)
        ax.text(ax.get_xlim()[0], 1.02, " fully spread", fontsize=7, color=MUTED, va="bottom")
    axes[1, 0].text(0.98, 0.04, "collapse check: 0 = collapsed", transform=axes[1, 0].transAxes, fontsize=7, ha="right",
                    color=MUTED)
    for ax in axes[0]:
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, cfg, "b1_tau_curves.png")
    cols = ["run_name", "loss", "temperature", "margin", "val_knn_top1", "val_knn_top5", "alignment", "uniformity",
            "z_std", "z_std_min", "best_epoch"]
    _write_csv(t[cols].sort_values(["loss", "temperature", "margin"]), cfg, "b1_tau_sweep.csv")


# --------------------------------------------------------------------------------------
# B1: main table
# --------------------------------------------------------------------------------------
def table(cfg, ctx):
    df = _protocol(cfg)
    df["setting"] = df.apply(lambda r: "k-NN" if r.protocol == "knn"
                             else f"LP {int(round(100 * r.label_fraction))}%", axis=1)
    order = ["k-NN", "LP 1%", "LP 10%", "LP 100%"]
    tags = [t for t in STYLE if t in df.tag.unique()]
    lines = []
    for ds in [d for d in DATASET_NAMES if d in df.dataset.unique()]:
        g = df[df.dataset == ds]
        g = g.assign(cell=g.apply(lambda r: f"{100 * r.test_top1:.1f} / {100 * r.test_top5:.1f}", axis=1))
        piv = g.pivot_table(index="tag", columns="setting", values="cell", aggfunc="first")
        piv = piv.reindex([t for t in tags if t in piv.index])[[c for c in order if c in piv.columns]]
        piv.index = [style(t)[2] for t in piv.index]
        lines += [f"### {DATASET_NAMES[ds]}: test top-1 / top-5 (%)", "", piv.fillna("-").to_markdown(), ""]
    full = _full_runs(cfg)
    if not full.empty:
        stats = full[["loss", "temperature", "margin", "augmentations", "val_knn_top1", "alignment", "uniformity",
                      "z_std", "z_std_min", "z_std_ref", "h_std"]].copy()
        stats["temperature"] = stats.apply(lambda r: "-" if r["loss"] == "triplet" else r.temperature, axis=1)
        stats["margin"] = stats.apply(lambda r: r.margin if r["loss"] == "triplet" else "-", axis=1)
        stats.index = [style(t)[2] for t in stats.index]
        lines += ["### Embedding statistics of z_hat on validation images (EVAL_AUGMENTATIONS views)",
                  "alignment: lower = views closer; uniformity: lower = more spread; z_std: per-dimension std, "
                  "z_std_ref = 1/sqrt(D) for fully spread unit vectors, ~0 = collapse", "",
                  stats.round(4).to_markdown(), ""]
    path = os.path.join(fig_dir(cfg), "b1_results_table.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"  wrote {path}")


def align_uniform(cfg, ctx):
    runs = _runs(cfg)
    runs = runs[runs["mode"] == "pretrain_simclr"]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for loss in LOSSES:
        g = runs[runs["loss"] == loss]
        color, marker, label = style(loss)
        sweep = g[g.run_name.str.contains("/")]
        ax.scatter(sweep.uniformity, sweep.alignment, c=color, marker=marker, s=18, alpha=0.45, edgecolors="none")
        full = g[~g.run_name.str.contains("/")]
        ax.scatter(full.uniformity, full.alignment, c=color, marker=marker, s=70, edgecolors=INK, linewidths=0.8,
                   label=f"{label}", zorder=3)
        for _, r in full.iterrows():
            ax.annotate(f"{100 * r.val_knn_top1:.1f}%", (r.uniformity, r.alignment), xytext=(5, 4),
                        textcoords="offset points", fontsize=7, color=color)
    ax.set(xlabel="Uniformity (lower = more spread on the sphere)",
           ylabel="Alignment (lower = views closer)",
           title="Alignment vs uniformity\n(large = full runs, labelled with val k-NN; small = sweep runs)")
    ax.legend(fontsize=7)
    _save(fig, cfg, "b1_align_uniform.png")


# --------------------------------------------------------------------------------------
# B1: batch-size sensitivity
# --------------------------------------------------------------------------------------
def batch_size(cfg, ctx):
    b64 = _runs(cfg, "sweep_batch/")
    t = _runs(cfg, "sweep_temperature/")
    rows = []
    for _, r in b64.iterrows():
        # The batch-256 twin: the same loss and the same tau (or m) in the same proxy setting.
        same = t[(t["loss"] == r["loss"]) & np.isclose(t.temperature, r.temperature) & np.isclose(t.margin, r.margin)]
        if r["loss"] == "triplet":
            same = t[(t["loss"] == "triplet") & np.isclose(t.margin, r.margin)]
        if same.empty:
            continue
        s = same.iloc[-1]
        rows.append({"loss": r["loss"], "temperature": r.temperature, "margin": r.margin,
                     "knn_b256": s.val_knn_top1, "knn_b64": r.val_knn_top1,
                     "delta_pts": 100 * (r.val_knn_top1 - s.val_knn_top1),
                     "rel_change": r.val_knn_top1 / s.val_knn_top1 - 1,
                     "z_std_b256": s.z_std, "z_std_b64": r.z_std,
                     "minutes_b256": s.train_minutes, "minutes_b64": r.train_minutes})
    if not rows:
        print("  no sweep_batch runs with a matching batch-256 run yet")
        return
    df = pd.DataFrame(rows)
    _write_csv(df, cfg, "b1_batch_size.csv")
    print(df.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    x = np.arange(len(df))
    for i, r in df.iterrows():
        color = style(r["loss"])[0]
        ax.bar(i - 0.2, 100 * r.knn_b256, 0.38, color=color)
        ax.bar(i + 0.2, 100 * r.knn_b64, 0.38, color=color, alpha=0.45, hatch="//", edgecolor="white")
        ax.annotate(f"{r.delta_pts:+.1f}", (i + 0.2, 100 * r.knn_b64), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [style(t)[2] for t in df["loss"]])
    ax.set(ylabel="Val k-NN top-1 (%)", title="Batch 256 (solid) vs 64 (hatched)\nproxy setting, same epochs")
    _save(fig, cfg, "b1_batch_size.png")


# --------------------------------------------------------------------------------------
# B1: hard negatives
# --------------------------------------------------------------------------------------
def _weight_profile(sim, pos, neg_mask, name, temperature, margin):
    """Per anchor: sort its negatives from hardest (most similar) to easiest and return the
    share of the anchor's total push that each rank gets, averaged over anchors [2N - 2]."""
    w = negative_weights(sim, pos, neg_mask, name, temperature, margin)
    order = sim.masked_fill(~neg_mask, float("-inf")).argsort(dim=1, descending=True)[:, :int(neg_mask[0].sum())]
    w_sorted = w.gather(1, order)
    total = w_sorted.sum(dim=1, keepdim=True)
    active = total.squeeze(1) > 0  # a triplet anchor with every negative outside the margin pushes nothing
    share = (w_sorted[active] / total[active]).mean(dim=0)
    return share.cpu().numpy(), active.float().mean().item(), (w > 0).float().sum().item() / neg_mask.sum().item()


@torch.no_grad()
def hard_negatives(cfg, ctx, n_batches=4, batch=256):
    """For each trained model, the similarities of a real batch (EVAL_AUGMENTATIONS views of val images,
    the training batch size), and how its own loss spreads the push over those negatives. For NT-Xent
    we also replay the same similarities with other temperatures: that isolates what tau does."""
    dm = _dm(cfg)
    x, _ = _val_subset(cfg, dm, n_batches * batch)
    dev = _device()
    rows, curves = [], {}
    for loss in LOSSES:
        ckpt = os.path.join(cfg.CHECKPOINT_DIR, f"pretrain_{loss}", "best.ckpt")
        if not os.path.exists(ckpt):
            print(f"  {ckpt} not found, skipped")
            continue
        model = SimCLR.load_from_checkpoint(ckpt, map_location="cpu").to(dev).eval()
        hp = model.hparams
        settings = [(loss, hp.temperature, hp.margin, "trained")]
        if loss == "nt_xent":
            settings += [("nt_xent", tau, hp.margin, "replay") for tau in (0.05, 0.1, 0.2, 0.5, 1.0)
                         if not np.isclose(tau, hp.temperature)]
        torch.manual_seed(cfg.SEED)
        batches = []
        for i in range(n_batches):
            x01 = to_float(x[i * batch:(i + 1) * batch].to(dev))
            z1 = model.project(contrastive_view(x01, cfg.EVAL_AUGMENTATIONS))
            z2 = model.project(contrastive_view(x01, cfg.EVAL_AUGMENTATIONS))
            batches.append(pair_similarities(z1, z2))
        for name, tau, m, kind in settings:
            prof, act_anchor, act_neg = zip(*[_weight_profile(s, p, nm, name, tau, m) for s, p, nm in batches])
            prof = np.mean(prof, axis=0)
            k = len(prof)
            label = f"{style(name)[2]} " + (f"m={m:g}" if name == "triplet" else f"τ={tau:g}")
            if kind == "replay":
                label += " (replayed)"
            curves[(loss, name, tau, kind)] = (prof, label)
            sims = torch.cat([s[nm].view(s.shape[0], -1) for s, _, nm in batches])
            pos = torch.cat([p for _, p, _ in batches])
            rows.append({"model": loss, "weighting": name, "temperature": tau, "margin": m, "kind": kind,
                         "share_top1pct": prof[:max(1, k // 100)].sum(), "share_top10pct": prof[:k // 10].sum(),
                         "uniform_top10pct": (k // 10) / k,
                         "anchors_with_push": np.mean(act_anchor), "negatives_with_push": np.mean(act_neg),
                         "mean_pos_sim": pos.mean().item(), "mean_neg_sim": sims.mean().item(),
                         "hardest_neg_sim": sims.max(dim=1).values.mean().item()})
    if not rows:
        return
    df = pd.DataFrame(rows)
    _write_csv(df, cfg, "b1_hard_negatives.csv")
    print(df.round(4).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    reds = plt.get_cmap("Blues")
    replay = [(k, v) for k, v in curves.items() if k[3] == "replay" or k[0] == "nt_xent"]
    replay.sort(key=lambda kv: kv[0][2])
    for i, (key, (prof, label)) in enumerate(replay):
        rank = np.arange(1, len(prof) + 1) / len(prof)
        lw = 2.4 if key[3] == "trained" else 1.4
        axes[0].plot(rank, np.cumsum(prof), color=reds(0.95 - 0.6 * i / max(1, len(replay) - 1)), lw=lw, label=label)
    for key, (prof, label) in curves.items():
        if key[3] == "trained":
            rank = np.arange(1, len(prof) + 1) / len(prof)
            axes[1].plot(rank, np.cumsum(prof), color=style(key[1])[0], label=label)
    for ax in axes:
        rank = np.linspace(0, 1, 50)
        ax.plot(rank, rank, color=MUTED, ls=":", lw=1, label="every negative equal")
        ax.set(xscale="log", xlim=(1 / 600, 1), ylim=(0, 1.02),
               xlabel="Negatives, hardest first (fraction of the 2N-2)", ylabel="Cumulative share of the push")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_title("NT-Xent: same similarities, different τ")
    axes[1].set_title("Each trained model, its own loss")
    fig.tight_layout()
    _save(fig, cfg, "b1_hard_negatives.png")


# --------------------------------------------------------------------------------------
# B2: augmentation ablation
# --------------------------------------------------------------------------------------
def heatmap(cfg, ctx):
    a = _runs(cfg, "sweep_augment/")
    if a.empty:
        print("  no sweep_augment runs yet")
        return
    a["entry"] = a.run_name.str.split("/", n=1).str[1]
    knn = dict(zip(a.entry, 100 * a.val_knn_top1))
    names = list(VIEW_AUGMENTATIONS)
    mat = np.full((len(names), len(names)), np.nan)
    for i, j in itertools.product(range(len(names)), repeat=2):
        if i == j:
            mat[i, j] = knn.get(names[i], np.nan)
        elif i > j:  # our order is fixed (crop -> color -> gray -> blur -> cutout), so a pair is one cell
            key = f"{names[j]}+{names[i]}"
            mat[i, j] = knn.get(key, np.nan)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(mat, cmap="Blues", vmin=np.nanmin(mat) - 1, vmax=np.nanmax(mat))
    for i, j in itertools.product(range(len(names)), repeat=2):
        if not np.isnan(mat[i, j]):
            dark = mat[i, j] > np.nanmin(mat) + 0.6 * (np.nanmax(mat) - np.nanmin(mat))
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK, fontweight="bold" if i == j else None)
    labels = [AUG_NAMES[n] for n in names]
    ax.set_xticks(range(len(names)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), labels)
    ax.grid(False)
    ax.set(xlabel="augmentation 1", ylabel="augmentation 2")
    extra = ", ".join(f"{k.replace('_', ' ')} {knn[k]:.1f}" for k in ("all_five", "simclr_default") if k in knn)
    ax.set_title(f"Val k-NN top-1 (%), NT-Xent, proxy setting\ndiagonal = alone; {extra}", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _save(fig, cfg, "b2_heatmap.png")
    cols = ["entry", "augmentations", "aug_probs", "val_knn_top1", "val_knn_top5", "val_pair_top1", "alignment",
            "uniformity", "z_std"]
    _write_csv(a[cols].sort_values("val_knn_top1", ascending=False), cfg, "b2_ablation.csv")


def aug_examples(cfg, ctx, n=4):
    """Rows: images. Columns: the original, each augmentation alone (always applied), then two
    views of the SimCLR default recipe and two of the best recipe, as the model sees them."""
    dm = _dm(cfg)
    x, _ = _val_subset(cfg, dm, n)
    x01 = to_float(x)
    best = _full_runs(cfg)
    best_recipe = best.loc["best", "augmentations"].split("+") if "best" in best.index else None
    best_probs = {}
    if best_recipe is not None:
        import json
        best_probs = json.loads(best.loc["best", "aug_probs"]) if isinstance(best.loc["best", "aug_probs"], str) else {}
    cols = [("original", None, None)] + [(AUG_NAMES[a], [a], {a: 1.0}) for a in VIEW_AUGMENTATIONS]
    cols += [("default view 1", SIMCLR_DEFAULT, {}), ("default view 2", SIMCLR_DEFAULT, {})]
    if best_recipe:
        cols += [("best view 1", best_recipe, best_probs), ("best view 2", best_recipe, best_probs)]
    torch.manual_seed(cfg.SEED)
    fig, axes = plt.subplots(n, len(cols), figsize=(1.15 * len(cols), 1.2 * n))
    for ci, (title, recipe, probs) in enumerate(cols):
        view = x01 if recipe is None else contrastive_view(x01, recipe, probs)
        for r in range(n):
            ax = axes[r, ci]
            ax.imshow(view[r].clamp(0, 1).permute(1, 2, 0).numpy())
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        axes[0, ci].set_title(title, fontsize=7)
    if best_recipe:
        fig.suptitle(f"Default = {'+'.join(SIMCLR_DEFAULT)} (SimCLR probabilities); "
                     f"best = {'+'.join(best_recipe)}", fontsize=8, y=1.0)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    _save(fig, cfg, "b2_aug_examples.png")


def recipe(cfg, ctx):
    """Full setting: the best loss with the SimCLR default recipe vs with our best recipe."""
    loss = _best_loss(cfg)
    df = _protocol(cfg)
    df = df[df.tag.isin([loss, "best"]) & ((df.protocol == "knn") | np.isclose(df.label_fraction, 1.0))]
    if df.tag.nunique() < 2:
        print("  evaluate_best has not run yet")
        return
    df["setting"] = df.protocol.map({"knn": "k-NN", "linear_probe": "LP 100%"})
    piv = df.pivot_table(index=["dataset", "setting"], columns="tag", values="test_top1").reset_index()
    piv["delta_pts"] = 100 * (piv["best"] - piv[loss])
    _write_csv(piv, cfg, "b2_recipe.csv")
    print(piv.round(4).to_string(index=False))
    full = _full_runs(cfg)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(piv))
    ax.bar(x - 0.2, 100 * piv[loss], 0.38, color=style(loss)[0], label=f"{style(loss)[2]}, SimCLR default recipe")
    ax.bar(x + 0.2, 100 * piv["best"], 0.38, color=style("best")[0],
           label=f"{style(loss)[2]}, best recipe ({full.loc['best', 'augmentations'] if 'best' in full.index else ''})")
    for i, r in piv.iterrows():
        ax.annotate(f"{r.delta_pts:+.1f}", (i + 0.2, 100 * r["best"]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xticks(x, [f"{DATASET_NAMES[d].split(' ')[0]}\n{s}" for d, s in zip(piv.dataset, piv.setting)])
    ax.set(ylabel="Test top-1 (%)", title="Default vs best recipe, full setting")
    ax.legend(fontsize=7)
    _save(fig, cfg, "b2_recipe.png")


@torch.no_grad()
def invariance(cfg, ctx, n=2000):
    """What the encoder learned to ignore. For each augmentation alone (always applied), the cosine
    similarity of h(x) and h(aug(x)), rescaled so 0 = as similar as two random images and 1 = identical:
        invariance = (cos(h(x), h(aug x)) - cos(h(x), h(x')) ) / (1 - cos(h(x), h(x')))
    An encoder that ignores colour scores near 1 under colour jitter."""
    dm = _dm(cfg)
    x, _ = _val_subset(cfg, dm, n)
    rows = []
    for tag, enc in ctx["encoders"].items():
        dev = next(enc.parameters()).device if any(True for _ in enc.parameters()) else _device()
        h0 = F.normalize(extract_features(enc, x), dim=1)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.SEED))
        base = (h0 * h0[perm]).sum(dim=1).mean().item()
        row = {"tag": tag, "random_pair_cos": base}
        for aug in VIEW_AUGMENTATIONS:
            torch.manual_seed(cfg.SEED)
            feats = []
            for i in range(0, n, 500):
                xa = contrastive_view(to_float(x[i:i + 500].to(dev)), [aug], {aug: 1.0})
                feats.append(enc(normalize(xa)).float().cpu())
            cos = (h0 * F.normalize(torch.cat(feats), dim=1)).sum(dim=1).mean().item()
            row[aug] = (cos - base) / (1 - base)
        rows.append(row)
    df = pd.DataFrame(rows)
    _write_csv(df, cfg, "b2_invariance.csv")
    print(df.round(3).to_string(index=False))
    mat = df[list(VIEW_AUGMENTATIONS)].values
    fig, ax = plt.subplots(figsize=(5.4, 0.45 * len(df) + 1.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, j in itertools.product(range(mat.shape[0]), range(mat.shape[1])):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if mat[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(VIEW_AUGMENTATIONS)), [AUG_NAMES[a] for a in VIEW_AUGMENTATIONS])
    ax.set_yticks(range(len(df)), [style(t)[2] for t in df.tag])
    ax.grid(False)
    ax.set_title("Invariance of h to each augmentation\n(1 = h unchanged, 0 = as different as another image)",
                 fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    _save(fig, cfg, "b2_invariance.png")


# --------------------------------------------------------------------------------------
# Extra figures for the slides (from Part A)
# --------------------------------------------------------------------------------------
def tsne(cfg, ctx):
    from sklearn.manifold import TSNE

    dm = _dm(cfg)
    rng = np.random.default_rng(cfg.SEED)
    classes = np.sort(rng.choice(dm.num_classes, 10, replace=False))
    mask = np.isin(dm.val_y.numpy(), classes)
    x, y = dm.val_x[mask], dm.val_y[mask].numpy()
    names = _class_words([dm.class_names[c] for c in classes])
    tags = [t for t in ctx["encoders"]]
    fig, axes = plt.subplots(1, len(tags), figsize=(3.2 * len(tags), 3.3), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, tag in zip(axes[0], tags):
        f = extract_features(ctx["encoders"][tag], x).numpy()
        f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)  # same cosine geometry as k-NN
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=cfg.SEED).fit_transform(f)
        for i, c in enumerate(classes):
            ax.scatter(*emb[y == c].T, s=6, color=cmap(i), label=names[i])
        sil = _silhouette(f, y)
        ax.set_title(f"{style(tag)[2]}\nsilhouette (cosine) = {sil:.3f}", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    axes[0][-1].legend(fontsize=6, markerscale=2, loc="center left", bbox_to_anchor=(1, 0.5))
    _save(fig, cfg, "b_tsne.png")


def _silhouette(f, y):
    from sklearn.metrics import silhouette_score
    return silhouette_score(f, y, metric="cosine")


def retrieval(cfg, ctx, n_query=4, n_nn=7):
    dm = _dm(cfg)
    rng = np.random.default_rng(cfg.SEED)
    q_idx = rng.choice(len(dm.test_y), n_query, replace=False)
    tags = [t for t in ["best", _best_loss(cfg), "dae"] if t in ctx["encoders"]]
    tags = list(dict.fromkeys(tags))
    fig, axes = plt.subplots(n_query * len(tags), n_nn + 1, figsize=(1.1 * (n_nn + 1), 1.15 * n_query * len(tags)),
                             squeeze=False)
    for ti, tag in enumerate(tags):
        enc = ctx["encoders"][tag]
        bank = F.normalize(extract_features(enc, dm.bank_x), dim=1)
        q = F.normalize(extract_features(enc, dm.test_x[q_idx]), dim=1)
        nn_idx = (q @ bank.T).topk(n_nn, dim=1).indices
        for qi in range(n_query):
            r = ti * n_query + qi
            imgs = [dm.test_x[q_idx[qi]]] + [dm.bank_x[j] for j in nn_idx[qi]]
            labels = [int(dm.test_y[q_idx[qi]])] + [int(dm.bank_y[j]) for j in nn_idx[qi]]
            for ci, (im, lab) in enumerate(zip(imgs, labels)):
                ax = axes[r, ci]
                ax.imshow(im.permute(1, 2, 0).numpy())
                ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_linewidth(2.5 if ci > 0 else 1)
                    s.set_color(MUTED if ci == 0 else ("#0ca30c" if lab == labels[0] else "#d03b3b"))
            axes[r, 0].set_ylabel(style(tag)[2] if qi == 0 else "", fontsize=8)
    axes[0, 0].set_title("query", fontsize=8)
    for ci in range(1, n_nn + 1):
        axes[0, ci].set_title(f"NN {ci}", fontsize=8)
    fig.subplots_adjust(top=1 - 0.35 / fig.get_figheight(), hspace=0.12, wspace=0.06)
    fig.suptitle("Nearest-neighbour retrieval on test queries (green border = same class, red = different)",
                 fontsize=9, y=1 - 0.08 / fig.get_figheight())
    _save(fig, cfg, "b_retrieval.png")


ANALYSES = dict(tau_curves=tau_curves, table=table, align_uniform=align_uniform, batch_size=batch_size,
                hard_negatives=hard_negatives, heatmap=heatmap, aug_examples=aug_examples, recipe=recipe,
                invariance=invariance, tsne=tsne, retrieval=retrieval)
NEEDS_ENCODERS = {"invariance", "tsne", "retrieval"}


def run_analyze(cfg=config):
    ctx = {}
    if NEEDS_ENCODERS & set(cfg.ANALYSES):
        ctx["encoders"] = load_tagged_encoders(cfg)
    for name in cfg.ANALYSES:
        print(f"== {name}")
        ANALYSES[name](cfg, ctx)
