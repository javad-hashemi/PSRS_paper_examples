"""Shared utilities for evaluating PSRS on the Ding et al. (2021) representation
-similarity benchmark (https://arxiv.org/abs/2108.01661).

Imported by each of the four standalone benchmark notebooks:
    benchmark1_layer_depth.ipynb
    benchmark2_pca_deletion.ipynb
    benchmark3_finetune_seed.ipynb
    benchmark4_challenge_set.ipynb

PSRS is turned into a symmetric distance:
    similarity(A, B) = min(PSRS(A -> B), PSRS(B -> A))
    distance(A, B)   = 1 - similarity(A, B)
The `min` measures the worst-case (bottleneck) information overlap between the two
representations.
"""

import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from psrs import PSRS
import psrs.psrs as _psrs_mod
import scipy.linalg as _sla
import torch
import torch.utils.data as _tud

warnings.filterwarnings("ignore")

# Cap the per-process thread count. Torch otherwise grabs every core, so running
# several of these notebooks at once oversubscribes the machine badly (each
# kernel fighting for the same 12 cores) and everything crawls.
TORCH_THREADS = 4
torch.set_num_threads(TORCH_THREADS)

# ---------------------------------------------------------------------------
# Two small, safe patches to the installed `psrs` package for this benchmark:
#
# 1) Robust Procrustes. `psrs` scores Procrustes similarity every epoch via
#    scipy's fast `gesdd` SVD, which raises "SVD did not converge" on some
#    near-degenerate BERT activation pairs. We keep the fast path and only fall
#    back to a jittered / `gesvd` SVD when it actually fails.
#
# 2) num_workers=0. `psrs` builds its DataLoader with num_workers=4, which
#    spawns and joins worker processes every epoch. For these small in-memory
#    tensors that overhead dominates runtime.
# ---------------------------------------------------------------------------
def _svd_robust(m):
    """Fast gesdd SVD; on non-convergence retry with jitter, then gesvd."""
    try:
        return np.linalg.svd(m)
    except np.linalg.LinAlgError:
        pass
    jitter = 1e-7 * np.linalg.norm(m) * np.random.RandomState(0).standard_normal(m.shape)
    try:
        return np.linalg.svd(m + jitter)
    except np.linalg.LinAlgError:
        return _sla.svd(m, lapack_driver="gesvd")


def _robust_procrustes(data1, data2):
    mtx1 = np.array(data1, dtype=np.double, copy=True)
    mtx2 = np.array(data2, dtype=np.double, copy=True)
    if mtx1.shape != mtx2.shape:
        raise ValueError("Input matrices must be of same shape")
    if mtx1.size == 0:
        raise ValueError("Input matrices must be >0 rows and >0 cols")
    mtx1 -= np.mean(mtx1, 0)
    mtx2 -= np.mean(mtx2, 0)
    norm1 = np.linalg.norm(mtx1)
    norm2 = np.linalg.norm(mtx2)
    if norm1 == 0 or norm2 == 0:
        raise ValueError("Input matrices must contain >1 unique points")
    mtx1 /= norm1
    mtx2 /= norm2
    u, w, vt = _svd_robust(mtx1.T @ mtx2)
    mtx2 = mtx2 @ (u @ vt).T * w.sum()
    return mtx1, mtx2, np.sum(np.square(mtx1 - mtx2))


_orig_dataloader = _tud.DataLoader


def _dataloader_no_workers(*args, **kwargs):
    kwargs["num_workers"] = 0
    kwargs.pop("persistent_workers", None)
    return _orig_dataloader(*args, **kwargs)


_psrs_mod.procrustes = _robust_procrustes
_psrs_mod.DataLoader = _dataloader_no_workers

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Unpacked Ding et al. resources (embeddings/ scores/ dists/ full_dfs/).
RESOURCES_PATH = pathlib.Path("/Users/javadhashemi/private_dev/sim_metric_resources")

# How many reference pairs to score per benchmark. None = all of them.
SAMPLE_MAX_PAIRS = None

# Reconstruction epochs. Every other PSRS hyperparameter is left at the
# package default, except the loss: the package default ("procrustes") diverges
# to NaN on these BERT activations, which the package itself warns about, so we
# use MSE - the loss the PSRS paper uses.
PSRS_EPOCHS = 100
PSRS_LOSS = "mse"

# Fixed seed so repeated runs give the same distances.
PSRS_SEED = 42

BASELINE_METRICS = ["Procrustes", "CKA", "PWCCA"]


# ---------------------------------------------------------------------------
# PSRS distance
# ---------------------------------------------------------------------------
def _psrs_similarity(source, target, random_state=PSRS_SEED):
    """Directed PSRS similarity: reconstruct `target` from `source`.

    Inputs must be (n_samples, n_features).
    """
    model = PSRS(space_a=source, space_b=target)
    model.reconstruct(epochs=PSRS_EPOCHS, loss_fn=PSRS_LOSS, random_state=random_state)
    return model.calculate_procrustes_similarity()


def psrs_distance(rep_a, rep_b, random_state=PSRS_SEED):
    """Symmetric PSRS distance between two representations.

    Representations arrive in sim_metric's (n_features, n_samples) orientation
    and are transposed to (n_samples, n_features) for PSRS.
    """
    a = np.ascontiguousarray(rep_a.T).astype(np.float32)
    b = np.ascontiguousarray(rep_b.T).astype(np.float32)
    sim_ab = _psrs_similarity(a, b, random_state)
    sim_ba = _psrs_similarity(b, a, random_state)
    return 1.0 - min(sim_ab, sim_ba)


# ---------------------------------------------------------------------------
# Embedding IO / preprocessing
# ---------------------------------------------------------------------------
def load_rep(dataset, architecture, seed, step, layer):
    """Load a raw representation saved by sim_metric (n_features x n_samples)."""
    path = (
        RESOURCES_PATH
        / "embeddings"
        / str(dataset)
        / str(architecture)
        / str(seed)
        / str(step)
        / str(layer)
        / "rep.npy"
    )
    return np.load(path)


def center_rows(rep):
    """Center each neuron (row) across samples (sim_metric preprocessing)."""
    return rep - rep.mean(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def rank_correlations(sub_df, metric_col, diff_col):
    x = np.asarray(sub_df[metric_col], dtype=float)
    y = np.asarray(sub_df[diff_col], dtype=float)
    return spearmanr(x, y).correlation, kendalltau(x, y).correlation


def summarize(sub_df, diff_col, psrs_col="PSRS"):
    """Tidy dataframe of Spearman rho / Kendall tau for PSRS and baselines."""
    rows = []
    for metric in [psrs_col] + [m for m in BASELINE_METRICS if m in sub_df.columns]:
        rho, tau = rank_correlations(sub_df, metric, diff_col)
        rows.append({"metric": metric, "spearman_rho": rho, "kendall_tau": tau})
    return pd.DataFrame(rows)


def limit_pairs(sub_df, random_state=0):
    """Keep at most SAMPLE_MAX_PAIRS rows. None keeps every pair."""
    if SAMPLE_MAX_PAIRS is not None and len(sub_df) > SAMPLE_MAX_PAIRS:
        return sub_df.sample(n=SAMPLE_MAX_PAIRS, random_state=random_state).reset_index(drop=True)
    return sub_df.reset_index(drop=True)


def compute_psrs_for_rows(sub_df, rep_loader):
    """Fill a `PSRS` column for `sub_df` using `rep_loader(row) -> (rep_a, rep_b)`.

    Prints one line per pair (flushed immediately) with elapsed time and an ETA,
    so a long run visibly makes progress.
    """
    vals = []
    n = len(sub_df)
    start = time.time()
    print(f"scoring {n} pairs ({PSRS_EPOCHS} epochs, 2 nets each)...", flush=True)
    for i, (_, row) in enumerate(sub_df.iterrows()):
        rep_a, rep_b = rep_loader(row)
        vals.append(psrs_distance(rep_a, rep_b))
        done = i + 1
        elapsed = time.time() - start
        eta = elapsed / done * (n - done)
        print(
            f"  [{done}/{n}] distance={vals[-1]:.4f}"
            f"  elapsed={elapsed / 60:.1f}m  eta={eta / 60:.1f}m",
            flush=True,
        )
    out = sub_df.copy()
    out["PSRS"] = vals
    return out


def plot_summary(summary_df, title):
    """Bar chart of rank correlations for PSRS vs. baselines (one benchmark)."""
    import matplotlib.pyplot as plt

    order = [m for m in ["PSRS"] + BASELINE_METRICS if m in list(summary_df["metric"])]
    s = summary_df.set_index("metric").loc[order]
    ax = s[["spearman_rho", "kendall_tau"]].plot(kind="bar", figsize=(8, 5))
    ax.set_ylabel("rank correlation with functional difference")
    ax.set_title(title)
    ax.axhline(0, color="black", linewidth=0.8)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
