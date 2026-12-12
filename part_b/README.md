# Part B: Contrastive learning on Tiny-ImageNet (SimCLR)

`part_b/` follows the course convention: it started as a copy of `part_a/` (itself grown from `lec5/`)
and then changed. Same layout and pipeline: `config.py`, `train.py`, `utils.py` (`parse_args` /
`build_model`), `model.py`, `datamodule.py`, `callbacks.py`, `augmentations.py`, `losses.py`.
Every method is a `LightningModule`, the data is a `LightningDataModule`, and **every run is
`train.py` with its own config file** in `configs/`.

```bash
cd part_b
pip install -r requirements.txt
python train.py --config configs/<run>.yaml                                  # one run
python train.py --config configs/<run>.yaml --set NUM_EPOCHS=2 TRAIN_PER_CLASS=20   # quick check
bash run_all.sh                                                             # every Part B run, in order
tensorboard --logdir tb_logs
```

A run's YAML file overrides the defaults in `config.py` (same UPPERCASE names). `--mode`,
`--dataset` and `--set NAME=VALUE` override the file. The merged values are saved to
`checkpoints/<RUN_NAME>/config.yaml`. On Colab, [`colab_train.ipynb`](colab_train.ipynb) only clones
the repo (`part_b/` and `part_a/results/`), installs it and runs `train.py`.

## Rerun from a fresh clone

Tested on a fresh clone with a new Python 3.12 virtual environment and nothing else installed.

1. `pip install -r requirements.txt` (about 2 minutes). The data needs about 3 GB of disk.
2. Quick check, a few minutes: `python train.py --config configs/pretrain_nt_xent.yaml --set NUM_EPOCHS=2 TRAIN_PER_CLASS=20`.
   The first run downloads Tiny-ImageNet and CIFAR-100 into `dataset/` by itself; there is no manual data step.
3. The report's final numbers, about 7 hours on an Apple M1 Pro: `bash run_all.sh`. The sweeps find their 37 runs
   already logged in `results/pretrain_runs.csv`, skip them (they finish in seconds) and choose τ, m and the recipe
   from those logged numbers. Everything after that is retrained: the four full-setting models, every evaluation and
   every figure.
4. Everything from scratch, sweeps included, about 9.5 hours: `mv results results_logged`, then `bash run_all.sh`.
5. `tensorboard --logdir logs/tensorboard` shows the committed logs; your own runs write to `tb_logs/`.

## What changed from Part A

| Part A | part_b | Why |
|---|---|---|
| `SimCLR` from lec4 (kept, unused) | `SimCLR(loss_name, temperature, margin, augmentations, aug_probs)`: the same encoder f_θ as Part A, a projector g = `Linear(256→512)–ReLU–Linear(512→128)`, views made on the GPU | B1/B2. The loss sees z = g(f(x)); we evaluate h = f(x), as in SimCLR. |
| `losses.py`: lec4's `nt_xent_loss`, `triplet_loss` | `nt_xent_loss`, `nt_logistic_loss`, `triplet_loss` in the assignment's notation; all three use the same 2N−2 negatives per anchor, in float32 | B1: three losses that differ only in the loss. `negative_weights` gives each loss's push on every negative (analysis only). |
| `augmentations.py`: DAE corruptions | + `random_resized_crop` (+flip), `color_jitter`, `random_grayscale`, `random_blur`, `cutout`, and `contrastive_view(x, recipe, probs)` | B2: a pool of five augmentations, applied to whole batches on the GPU. |
| `evaluation.py` | + `embedding_stats`: alignment, uniformity, per-dimension std of ẑ (and of h) | B1's collapse check, stored with every run in `results/pretrain_runs.csv`. |
| `tune.py` (Optuna) | `sweep.py` (mode `sweep`): a list of `pretrain_simclr` runs from one config file | B1 tunes one number per loss and B2 needs a fixed grid (every single and every pair), so a list fits better than a search. |
| `analyze.py` (A figures) | Rewritten for B1/B2 (below) | Report figures. |

`tune.py`, the `AutoEncoder` and the `pretrain`/`tune` modes are still there unchanged, so Part A's
runs still work from this folder.

## Modes (`MODEL_NAME` in the config file, or `--mode`)

| Mode | Does |
|---|---|
| `pretrain_simclr` | Trains `SimCLR` on unlabelled Tiny-ImageNet with `CONTRASTIVE_LOSS`, `TEMPERATURE` / `TRIPLET_MARGIN` and the view recipe `AUGMENTATIONS` / `AUG_PROBS`; keeps the epoch with the best val k-NN, saves the encoder, appends a row (with alignment / uniformity / std) to `results/pretrain_runs.csv`. |
| `sweep` | Every entry of `SWEEP` is one `pretrain_simclr` run (`sweep.py`), then writes the selected config to `results/best_configs/`. |
| `knn`, `linear_probe`, `evaluate` | Protocols for the encoder in `ENCODER_PATH` on Tiny-ImageNet and CIFAR-100 → `results/protocol.csv`. |
| `analyze` | Figures and tables → `results/figures/`. |

## Setup

Everything Part A fixed stays fixed: the encoder f_θ (`Conv(3→32,s2)–ReLU–Conv(32→64,s2)–ReLU–Flatten–Linear(16384→256)`),
the splits (train 90k / val 10k = 50 per class / test = official val, seed 42), the k-NN protocol (cosine, k = 20,
similarity-weighted vote), the linear probe (frozen, standardized features, weight decay chosen on val, 1/10/100% labels)
and the CIFAR-100 transfer set. Part A's numbers on the same splits are read from `../part_a/results/protocol.csv`.

| Item | Setting | Why |
|---|---|---|
| Fixed across losses (B1) | encoder, projector (→128), augmentations (SimCLR default), batch 256, epochs, AdamW lr 1e-3 / wd 1e-4 + cosine, `16-mixed` | The assignment: only τ (and m) may change. |
| SimCLR default recipe | crop (scale 0.08–1) + flip, colour jitter s = 1 (p 0.8), grayscale (p 0.2), Gaussian blur σ 0.1–2 (p 0.5) | SimCLR's ImageNet recipe; the 64×64 images get a 7-pixel blur kernel (≈10% of the side, as in SimCLR). |
| Proxy setting (sweeps) | 150 images/class (30k), 30 epochs, k-NN bank 100/class, selection by val k-NN | About 5 minutes per run, so B1 (12 + 3 runs) and B2 (17 runs) fit. |
| Full setting | 90k images, 100 epochs | The final numbers. |
| τ grid | NT-Xent 0.02, 0.05, 0.1, 0.2, 0.5, 1.0; NT-Logistic 0.05, 0.1, 0.2, 0.5, 1.0 | Covers sharp to flat; SimCLR's values (0.1–0.5) are inside. The first grid was 0.1–1.0; 0.05 and then 0.02 were added because NT-Xent peaked at the low edge, so its optimum (0.05) is bracketed. |
| m grid (triplet) | 0.1, 0.25, 0.5, 1.0 | On cosine similarities, which lie in [−1, 1]: from a thin margin to half the range. |
| Embedding statistics | on 10k val images, two views from `EVAL_AUGMENTATIONS` (same for every model) | Alignment and uniformity (Wang & Isola, 2020); std of ẑ per dimension vs 1/√128 = 0.088 (collapse check). |

### The augmentation pool (B2)

| Augmentation | Why it is in the pool |
|---|---|
| Random resized crop + flip | Two crops of one image force the encoder to match parts with the whole (and with each other): the strongest single cue in SimCLR. |
| Colour jitter (brightness, contrast, saturation, hue) | Crops of one image share a colour histogram, so without it the encoder can match views by colour alone. |
| Grayscale | Removes colour completely; a harder version of the same shortcut. |
| Gaussian blur | Removes fine texture, so the encoder cannot match views by high-frequency detail. |
| Cutout (16–32 px mean-coloured square) | Hides a part of the object, so the encoder must use more than one region. Not in SimCLR; it is our fifth, an occlusion invariance. |

In the ablation every chosen augmentation is always applied (probability 1), so each cell measures the
augmentation itself, in the fixed order crop → colour → gray → blur → cutout.

## Run order (`run_all.sh`)

| # | Config | Answers |
|---|---|---|
| 1 | `configs/sweep_temperature.yaml` | **B1**: τ for NT-Xent and NT-Logistic, m for the triplet, proxy setting. Writes `results/best_configs/pretrain_<loss>.yaml`. |
| 2 | copy them over `configs/pretrain_<loss>.yaml` (and commit) | |
| 3 | `configs/sweep_batch.yaml` | **B1**: each loss with its tuned τ / m at batch 64; batch 256 is the same run in step 1. |
| 4 | `configs/pretrain_{nt_xent,nt_logistic,triplet}.yaml`, `configs/evaluate_<loss>.yaml` | **B1**: full setting; k-NN and linear probe on Tiny-ImageNet and CIFAR-100. |
| 5 | `configs/sweep_augment.yaml` | **B2**: every augmentation alone and every pair (NT-Xent, its tuned τ, proxy), plus all five and the SimCLR default. Writes `pretrain_best.yaml` (best recipe + best full-setting loss). |
| 6 | copy it over `configs/pretrain_best.yaml`, then `pretrain_best`, `evaluate_best` | **B2**: the best recipe in the full setting, compared with the SimCLR default recipe of the same loss. |
| 7 | `configs/analyze.yaml` | All figures and tables. |

### Outputs → report sections

| Output (`results/figures/`) | Section |
|---|---|
| `b1_tau_curves.png`, `b1_tau_sweep.csv` | B1: val k-NN and the collapse check vs τ / m |
| `b1_results_table.md` | B1: test k-NN / linear probe, Tiny-ImageNet and CIFAR-100, the three losses + best recipe + Part A's DAE / supervised / random; alignment, uniformity, std of ẑ |
| `b1_align_uniform.png` | B1: alignment vs uniformity of every run |
| `b1_batch_size.{png,csv}` | B1: batch 64 vs 256, which loss is most sensitive |
| `b1_hard_negatives.{png,csv}` | B1: share of the push on the hardest negatives, per loss and for NT-Xent at several τ |
| `b2_heatmap.png`, `b2_ablation.csv` | B2: singles and pairs (SimCLR Fig. 5) |
| `b2_aug_examples.png` | B2: each augmentation and two views of each recipe |
| `b2_recipe.{png,csv}` | B2: default vs best recipe, full setting, incl. CIFAR-100 |
| `b2_invariance.{png,csv}` | B2: what each encoder learned to ignore (similarity of h(x) and h(aug x)) |
| `b_tsne.png`, `b_retrieval.png` | Extra figures for the slides |

## Reproducibility

* Fixed seed (42) for splits, label subsets, initialization, data order and the augmentations of the statistics.
* Each run saves its merged config (`checkpoints/<run>/config.yaml`) and its per-epoch k-NN history (`history.json`).
* Console logs of every run are in `logs/`. TensorBoard logs (losses, positive / negative similarity, k-NN per
  epoch, a grid of the training views) go to `tb_logs/` (gitignored); the scalars of every run behind the report
  are committed in `logs/tensorboard/`: `tensorboard --logdir logs/tensorboard`.
* Datasets and checkpoints are not committed (`.gitignore`). `results/` (CSVs, figures) and `logs/` are.
* Data source as in Part A (Tiny-ImageNet from cs231n.stanford.edu; see `part_a/README.md`). All runs here were
  done locally on an Apple M1 Pro (PyTorch MPS, `16-mixed`).
