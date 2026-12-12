"""Contrastive losses for Part B (B1). lec4 had nt_xent_loss and triplet_loss; Part B adds
nt_logistic_loss and writes all three in the assignment's notation.

Notation (as in the assignment). A batch of N images gives 2N views. z_hat = z / ||z||, and
s_ik is the cosine similarity of views i and k. For anchor i, j is its positive view and
N(i) holds the other 2N - 2 views, which serve as negatives. tau is the temperature.

Every loss takes the projections of the two views, z1 and z2 [N, D], and averages over all
2N anchors (each view is an anchor once).

The similarities are computed in float32. With 16-bit mixed precision, exp(s / tau) overflows
for small tau (exp(1 / 0.05) is about 5e8, far above the float16 maximum of 65504).
"""
import torch
import torch.nn.functional as F

LOSSES = ("nt_xent", "nt_logistic", "triplet")


def pair_similarities(z1, z2):
    """Cosine similarities of all 2N views.

    Returns sim [2N, 2N], pos [2N] (s_ij for every anchor i) and neg_mask [2N, 2N],
    which is True exactly on the 2N - 2 negatives of each row.
    """
    z = F.normalize(torch.cat([z1, z2], dim=0).float(), dim=1)  # [2N, D]
    sim = z @ z.T  # [2N, 2N]
    two_n = sim.shape[0]
    idx = torch.arange(two_n, device=sim.device)
    partner = (idx + two_n // 2) % two_n  # view k of image i sits at row i, its partner at i +- N
    pos = sim[idx, partner]  # [2N]
    neg_mask = torch.ones_like(sim, dtype=torch.bool)
    neg_mask[idx, idx] = False  # a view is not its own negative
    neg_mask[idx, partner] = False  # the positive is not a negative
    return sim, pos, neg_mask


def nt_xent_loss(z1, z2, temperature):
    """NT-Xent (Chen et al., 2020), the SimCLR loss.

    l_ij = -log( exp(s_ij / tau) / sum_{k != i} exp(s_ik / tau) )

    The denominator runs over every other view, the positive included, as in SimCLR and lec4.
    Written with logsumexp, which is the same number but cannot overflow.
    """
    sim, pos, _ = pair_similarities(z1, z2)
    logits = sim / temperature
    eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(eye, float("-inf"))  # k != i
    return -(pos / temperature - torch.logsumexp(logits, dim=1)).mean()


def nt_logistic_loss(z1, z2, temperature):
    """NT-Logistic: one independent binary decision per pair (positive or not).

    l_i = -log sigma(s_ij / tau) - 1/|N(i)| * sum_{k in N(i)} log sigma(-s_ik / tau)

    Each negative is pushed away on its own. Unlike NT-Xent there is no softmax over the
    negatives, so a hard negative does not get more weight than the others just for being hard.
    """
    sim, pos, neg_mask = pair_similarities(z1, z2)
    pos_term = F.logsigmoid(pos / temperature)  # [2N]
    neg_term = (F.logsigmoid(-sim / temperature) * neg_mask).sum(dim=1) / neg_mask.sum(dim=1)
    return -(pos_term + neg_term).mean()


def triplet_loss(z1, z2, margin):
    """Margin triplet loss in the assignment's form, on cosine similarities.

    l_i = 1/|N(i)| * sum_{k in N(i)} max(0, s_ik - s_ij + m)

    A negative only contributes while it is within the margin m of the positive. lec4 wrote the
    same idea with squared distances, d = 2 - 2s, and only z2 as negatives; here every one of
    the 2N - 2 other views is a negative, so all three losses see the same negatives.
    """
    if margin < 0:
        raise ValueError("margin must be non-negative")
    sim, pos, neg_mask = pair_similarities(z1, z2)
    hinge = F.relu(sim - pos.unsqueeze(1) + margin) * neg_mask  # [2N, 2N]
    return (hinge.sum(dim=1) / neg_mask.sum(dim=1)).mean()


def contrastive_loss(name, z1, z2, temperature, margin):
    if name == "nt_xent":
        return nt_xent_loss(z1, z2, temperature)
    if name == "nt_logistic":
        return nt_logistic_loss(z1, z2, temperature)
    if name == "triplet":
        return triplet_loss(z1, z2, margin)
    raise ValueError(f"Unknown loss {name!r}. Choose from {LOSSES}")


@torch.no_grad()
def negative_weights(sim, pos, neg_mask, name, temperature, margin):
    """How much each negative pushes on its anchor: |d loss / d s_ik| for every negative.

    Used only for analysis (the hard-negative question of B1), never for training.
      nt_xent     : softmax weight exp(s_ik / tau) / sum_k exp(s_ik / tau), larger for harder negatives
      nt_logistic : sigma(s_ik / tau) / tau / |N(i)|, grows with s_ik but each negative separately
      triplet     : 1 / |N(i)| when the negative is inside the margin, else 0
    """
    n_neg = neg_mask.sum(dim=1, keepdim=True)
    if name == "nt_xent":
        eye = torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
        w = torch.softmax((sim / temperature).masked_fill(eye, float("-inf")), dim=1) / temperature
    elif name == "nt_logistic":
        w = torch.sigmoid(sim / temperature) / temperature / n_neg
    elif name == "triplet":
        w = ((sim - pos.unsqueeze(1) + margin) > 0).float() / n_neg
    else:
        raise ValueError(name)
    return w * neg_mask
