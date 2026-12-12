"""Frozen-encoder evaluation: feature extraction, k-NN, the linear probe, and (Part B) the
alignment / uniformity / collapse check of the projection-head embeddings.

k-NN is new in Part A (the assignment's first protocol). The linear probe trains lec5's
EncoderClassifier with the encoder frozen, on features computed once.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset

import config
from augmentations import contrastive_view, normalize, test_corruption, to_float
from model import encode


def device_of(module):
    for t in list(module.parameters()) + list(module.buffers()):
        return t.device
    return torch.device("cpu")


@torch.no_grad()
def extract_features(encoder, x_uint8, batch_size=1024, layer="h", corruption=None, severity=0, seed=0):
    """Run a frozen encoder over uint8 images [N, 3, 64, 64] -> float features [N, D] on the CPU.

    corruption and severity apply a test-time shift (augmentations.test_corruption) first.
    """
    was_training = encoder.training
    encoder.eval()
    dev = device_of(encoder)
    gen = torch.Generator().manual_seed(seed)
    feats = []
    for i in range(0, len(x_uint8), batch_size):
        x01 = to_float(x_uint8[i:i + batch_size].to(dev))
        if corruption is not None and severity > 0:
            x01 = test_corruption(x01, corruption, severity, generator=gen)
        feats.append(encode(encoder, normalize(x01), layer).float().cpu())
    encoder.train(was_training)
    return torch.cat(feats)


@torch.no_grad()
def knn_predict(bank_f, bank_y, query_f, num_classes, k=20, chunk=1024):
    """Similarity-weighted k-NN on the cosine similarity of l2-normalized features.

    Each of the k nearest bank items votes for its class with its cosine similarity.
    Returns class scores [Nq, C]: top-1 is the argmax, top-5 the 5 largest.
    """
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    bank = F.normalize(bank_f.to(dev), dim=1)
    bank_y = bank_y.to(dev)
    out = []
    for i in range(0, len(query_f), chunk):
        q = F.normalize(query_f[i:i + chunk].to(dev), dim=1)
        sim = q @ bank.T  # [n, N_bank]
        top_sim, top_idx = sim.topk(k, dim=1)  # [n, k]
        votes = torch.zeros(q.size(0), num_classes, device=dev)
        votes.scatter_add_(1, bank_y[top_idx], top_sim)
        out.append(votes.cpu())
    return torch.cat(out)


def topk_acc(scores, y, k):
    return (scores.topk(k, dim=1).indices == y.view(-1, 1)).any(dim=1).float().mean().item()


def knn_eval(encoder, bank_x, bank_y, query_x, query_y, num_classes, k=20, layer="h", **corr):
    bank_f = extract_features(encoder, bank_x, layer=layer)
    query_f = extract_features(encoder, query_x, layer=layer, **corr)
    scores = knn_predict(bank_f, bank_y, query_f, num_classes, k=k)
    return {"top1": topk_acc(scores, query_y, 1), "top5": topk_acc(scores, query_y, 5), "pred": scores.argmax(1)}


def train_linear_probe(train_f, train_y, val_f, val_y, num_classes, logger=None):
    """Train the head of a frozen EncoderClassifier for each weight decay in PROBE_WEIGHT_DECAYS,
    and keep the one with the best validation accuracy.

    Returns (best_model, best_weight_decay, {weight_decay: val_top1}).
    """
    from train import make_trainer  # late import: train.py imports this module
    from utils import build_model

    mean, std = train_f.mean(0), train_f.std(0) + 1e-6
    batch_size = min(config.PROBE_BATCH_SIZE, len(train_y))
    train_dl = DataLoader(TensorDataset(train_f, train_y), batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(TensorDataset(val_f, val_y), batch_size=4096)
    # 1% of the labels is only a few batches per epoch: train for at least PROBE_MIN_STEPS steps.
    epochs = max(config.PROBE_EPOCHS, math.ceil(config.PROBE_MIN_STEPS / len(train_dl)))
    best, best_wd, scores = None, None, {}
    for wd in config.PROBE_WEIGHT_DECAYS:
        pl.seed_everything(config.SEED, verbose=False)
        # The encoder is not needed (features are precomputed), so a random one keeps this light.
        probe = build_model("linear_probe", num_classes, epochs, encoder_path="random",
                            in_features=train_f.shape[1], feat_mean=mean, feat_std=std, probe_weight_decay=wd)
        trainer = make_trainer(epochs, logger=logger, precision="32", enable_progress_bar=False)
        trainer.fit(probe, train_dl, val_dl)
        acc = trainer.validate(probe, val_dl, verbose=False)[0]["val_accuracy"]
        scores[wd] = acc
        if best is None or acc > scores[best_wd]:
            best, best_wd = probe, wd
    return best, best_wd, scores


@torch.no_grad()
def probe_predict(probe, feats):
    probe.eval()
    return probe(feats.to(probe.head.weight.device)).float().cpu()


def per_class_accuracy(pred, y, num_classes):
    pred, y = np.asarray(pred), np.asarray(y)
    return np.array([(pred[y == c] == c).mean() for c in range(num_classes)])


@torch.no_grad()
def embedding_stats(model, x_uint8, recipe, seed=0, batch_size=512, n_uniformity=5000):
    """B1: alignment, uniformity and a collapse check of z_hat = z / ||z|| on held-out images.

    Two random views of every image go through encoder and projector (model.project).
      alignment  = E ||z_hat_i - z_hat_j||^2 over positive pairs (Wang & Isola, 2020). Lower = the
                   two views of one image land closer together.
      uniformity = log E exp(-2 ||z_hat_a - z_hat_b||^2) over pairs of different images. Lower (more
                   negative) = the embeddings spread more evenly over the sphere.
      z_std      = per-dimension std of z_hat across images, averaged over dimensions (and its
                   minimum). A collapsed head gives ~0; fully spread unit vectors give ~1/sqrt(D).
      h_std      = the same for the l2-normalized representation h, which is what we evaluate.
    The views always use `recipe` (EVAL_AUGMENTATIONS), so every model is measured alike.
    """
    was_training = model.training
    model.eval()
    dev = device_of(model)
    torch.manual_seed(seed)  # the same views for every model
    z1s, z2s, hs = [], [], []
    for i in range(0, len(x_uint8), batch_size):
        x01 = to_float(x_uint8[i:i + batch_size].to(dev))
        xi, xj = contrastive_view(x01, recipe), contrastive_view(x01, recipe)
        h = model.encoder(normalize(xi))
        z1s.append(F.normalize(model.projector(h).float(), dim=1).cpu())
        z2s.append(F.normalize(model.project(xj).float(), dim=1).cpu())
        hs.append(F.normalize(model.encoder(normalize(x01)).float(), dim=1).cpu())
    model.train(was_training)
    z1, z2, h = torch.cat(z1s), torch.cat(z2s), torch.cat(hs)
    keep = torch.randperm(len(z1), generator=torch.Generator().manual_seed(seed))[:n_uniformity]
    sq_dist = torch.pdist(z1[keep]).pow(2)  # all pairs of different images
    z_std = z1.std(dim=0)
    return {
        "alignment": (z1 - z2).pow(2).sum(dim=1).mean().item(),
        "uniformity": torch.log(torch.exp(-2 * sq_dist).mean()).item(),
        "z_std": z_std.mean().item(),
        "z_std_min": z_std.min().item(),
        "z_std_ref": 1 / math.sqrt(z1.shape[1]),
        "h_std": h.std(dim=0).mean().item(),
    }
