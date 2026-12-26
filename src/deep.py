"""Deep detectors (PyTorch): a fully connected autoencoder and Deep SVDD, behind the ``Detector`` interface.

Both are trained on the TRAIN split without labels. A seeded 10% of the training rows is held out *inside* ``fit`` for
early stopping (an unlabelled reconstruction / distance loss), so the validation split with churn labels is used only
by the grid search, exactly as for the other methods.

Reproducibility: training runs on the CPU with fixed seeds, on ONE thread and in float64. In float32, rounding
differences (from thread scheduling and between CPU types) grew during training: two Kaggle runs of the same commit gave
Deep SVDD validation PR-AUC 0.224 and 0.240 and chose different representation sizes. Deep SVDD is also sensitive to
the seed itself, so its grid search averages over several seeds (``detectors.grid_search(..., seeds=...)``).
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from src.detectors import Detector

DTYPE = torch.float64  # float32 rounding differences between CPU types grew into different Deep SVDD models


def _seed_everything(seed: int) -> None:
    """Seed PyTorch and NumPy."""
    torch.manual_seed(seed)
    np.random.seed(seed)


@contextmanager
def single_thread() -> Iterator[None]:
    """Run PyTorch on one CPU thread (bit-for-bit reproducible sums), then restore the previous setting."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _mlp(sizes: list[int], bias: bool = True, last_activation: bool = False) -> nn.Sequential:
    """Fully connected layers ``sizes[0] -> ... -> sizes[-1]`` with LeakyReLU between them."""
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(nn.Linear(a, b, bias=bias, dtype=DTYPE))
        if i < len(sizes) - 2 or last_activation:
            layers.append(nn.LeakyReLU(0.1))
    return nn.Sequential(*layers)


def _split_holdout(X: np.ndarray, frac: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded split of the training rows into a fitting part and an unlabelled early-stopping part."""
    idx = np.random.default_rng(seed).permutation(len(X))
    n_hold = max(1, int(round(frac * len(X)))) if len(X) > 10 else 0
    t = torch.as_tensor(np.asarray(X, dtype=np.float64))
    return t[idx[n_hold:]], t[idx[:n_hold]] if n_hold else t[idx[:1]]


def _batched(model: nn.Module, X: torch.Tensor, fn, batch_size: int = 8192) -> np.ndarray:
    """Apply ``fn(model, batch)`` in eval mode over ``X`` in batches and concatenate the per-row results."""
    model.eval()
    out = []
    with torch.no_grad(), single_thread():
        for i in range(0, len(X), batch_size):
            out.append(fn(model, X[i : i + batch_size]))
    return torch.cat(out).numpy()


class _Trainer:
    """Mini-batch Adam with early stopping on the held-out loss; keeps the best weights and the loss history."""

    def __init__(
        self,
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        patience: int,
        seed: int,
        min_delta: float = 0.0,
    ) -> None:
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.weight_decay, self.patience, self.seed = weight_decay, patience, seed
        self.min_delta = min_delta  # an epoch counts as an improvement only if the loss falls by this RELATIVE amount

    def run(self, model: nn.Module, loss_rows, X_fit: torch.Tensor, X_hold: torch.Tensor) -> list[dict]:
        """``loss_rows(model, batch)`` returns one loss per row; the mean is minimised."""
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator().manual_seed(self.seed)
        history, best, best_state, bad = [], np.inf, copy.deepcopy(model.state_dict()), 0
        for epoch in range(1, self.epochs + 1):
            model.train()
            perm = torch.randperm(len(X_fit), generator=gen)
            total = 0.0
            for i in range(0, len(X_fit), self.batch_size):
                batch = X_fit[perm[i : i + self.batch_size]]
                loss = loss_rows(model, batch).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            hold = float(_batched(model, X_hold, loss_rows).mean())
            history.append({"epoch": epoch, "train_loss": total / len(X_fit), "holdout_loss": hold})
            if hold < best:  # always keep the best weights ...
                best_state = copy.deepcopy(model.state_dict())
            if hold < best * (1 - self.min_delta) - 1e-12:  # ... but only a clear improvement resets the patience
                bad = 0
            else:
                bad += 1
            best = min(best, hold)
            if bad >= self.patience:
                break
        model.load_state_dict(best_state)
        return history


class Autoencoder(Detector):
    """Fully connected autoencoder; the anomaly score is the per-user mean squared reconstruction error.

    The encoder maps the d inputs through ``hidden`` layers to a ``bottleneck`` code; the decoder mirrors it. Trained
    to reproduce *normal* users, it reconstructs users with unusual feature combinations badly. Unlike PCA it can
    learn non-linear structure.
    """

    name = "Autoencoder"

    def __init__(
        self,
        bottleneck: int = 8,
        hidden: tuple[int, ...] = (32,),
        epochs: int = 300,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 5,
        min_delta: float = 1e-3,
        holdout: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.bottleneck, self.hidden = bottleneck, tuple(hidden)
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.weight_decay, self.patience, self.holdout = weight_decay, patience, holdout
        self.min_delta = min_delta  # stop when the held-out loss improves by < 0.1% for `patience` epochs
        self.random_state = random_state

    @staticmethod
    def _rows(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return ((model(x) - x) ** 2).mean(dim=1)

    def fit(self, X: np.ndarray) -> Autoencoder:
        with single_thread():
            return self._fit(X)

    def _fit(self, X: np.ndarray) -> Autoencoder:
        _seed_everything(self.random_state)
        d = X.shape[1]
        enc = [d, *self.hidden, self.bottleneck]
        self.model_ = nn.Sequential(_mlp(enc, last_activation=True), _mlp(enc[::-1]))
        X_fit, X_hold = _split_holdout(X, self.holdout, self.random_state)
        trainer = _Trainer(
            self.epochs, self.batch_size, self.lr, self.weight_decay, self.patience, self.random_state, self.min_delta
        )
        self.history_ = trainer.run(self.model_, self._rows, X_fit, X_hold)
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """The network's output for every row of ``X``."""
        return _batched(self.model_, torch.as_tensor(np.asarray(X, dtype=np.float64)), lambda m, x: m(x))

    def score(self, X: np.ndarray) -> np.ndarray:
        return _batched(self.model_, torch.as_tensor(np.asarray(X, dtype=np.float64)), self._rows)


class DeepSVDD(Detector):
    """Deep Support Vector Data Description, one-class objective (Ruff et al., ICML 2018).

    A network phi maps every user to a ``rep_dim``-dimensional representation and is trained to pull the training
    users as close as possible to a fixed centre c: minimise mean ||phi(x) - c||^2 (+ weight decay). Normal users end
    up in a small hypersphere around c; the anomaly score is the squared distance ||phi(x) - c||^2.

    Three design rules prevent the trivial solution "map everything to c" (hypersphere collapse):

    1. c is fixed before training (mean of the initial representations of the training users), never learned;
    2. no bias terms anywhere in phi (a bias alone could output c for every input);
    3. unbounded activations (LeakyReLU), so phi cannot saturate to a constant.

    ``pretrain_epochs`` > 0 first trains phi as the encoder of an autoencoder (with a bias-free decoder) and uses those
    weights to initialise phi and compute c, as in the original paper; 0 starts from random weights.

    ``objective="soft-boundary"`` learns a radius R as well: minimise R^2 + 1/nu * mean max(0, ||phi(x) - c||^2 - R^2).
    Only users outside the sphere are pulled in, so users already inside stop shrinking towards c. As in the paper,
    the first ``warmup`` epochs use the one-class objective; then R^2 is set after every epoch to the (1 - nu) quantile
    of the training distances. Training runs for all ``epochs``: the loss falls whenever R shrinks, so a lower held-out
    loss would not mean a better model. The score is ||phi(x) - c||^2 - R^2 (positive = outside the sphere).
    """

    name = "Deep SVDD"

    def __init__(
        self,
        rep_dim: int = 16,
        hidden: tuple[int, ...] = (64, 32),
        pretrain_epochs: int = 20,
        epochs: int = 100,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        patience: int = 5,
        min_delta: float = 1e-2,
        pretrain_lr: float = 1e-3,
        pretrain_patience: int = 5,
        holdout: float = 0.1,
        eps: float = 0.1,
        random_state: int = 42,
        objective: str = "one-class",
        nu: float = 0.05,
        warmup: int = 10,
    ) -> None:
        if objective not in {"one-class", "soft-boundary"}:
            raise ValueError(f"unknown objective {objective!r}")
        if not 0 < nu <= 1:
            raise ValueError(f"nu must be in (0, 1], got {nu}")
        self.objective, self.nu, self.warmup = objective, nu, warmup
        self.rep_dim, self.hidden = rep_dim, tuple(hidden)
        self.pretrain_epochs, self.epochs, self.batch_size, self.lr = pretrain_epochs, epochs, batch_size, lr
        self.weight_decay, self.patience, self.holdout = weight_decay, patience, holdout
        # The one-class loss keeps shrinking slowly as phi contracts towards c, so training stops once the held-out
        # distance improves by less than 1% over `patience` epochs (a smoothed early stop, against near-collapse).
        self.min_delta = min_delta
        self.pretrain_lr, self.pretrain_patience = pretrain_lr, pretrain_patience  # the autoencoder pretraining
        self.eps = eps  # centre coordinates closer to 0 than eps are pushed to +-eps (a 0 coordinate is trivial)
        self.random_state = random_state

    def _rows(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return ((model(x) - self.c_) ** 2).sum(dim=1)

    def fit(self, X: np.ndarray) -> DeepSVDD:
        with single_thread():
            return self._fit(X)

    def _fit(self, X: np.ndarray) -> DeepSVDD:
        _seed_everything(self.random_state)
        sizes = [X.shape[1], *self.hidden, self.rep_dim]
        self.model_ = _mlp(sizes, bias=False)
        X_fit, X_hold = _split_holdout(X, self.holdout, self.random_state)
        self.pretrain_history_: list[dict] = []
        if self.pretrain_epochs > 0:
            decoder = _mlp(sizes[::-1], bias=False)
            ae = nn.Sequential(self.model_, nn.LeakyReLU(0.1), decoder)
            pre = _Trainer(
                self.pretrain_epochs,
                self.batch_size,
                self.pretrain_lr,
                self.weight_decay,
                self.pretrain_patience,
                self.random_state,
            )
            self.pretrain_history_ = pre.run(ae, Autoencoder._rows, X_fit, X_hold)
        c = torch.as_tensor(_batched(self.model_, X_fit, lambda m, x: m(x)).mean(axis=0))
        c[(c.abs() < self.eps) & (c < 0)] = -self.eps
        c[(c.abs() < self.eps) & (c >= 0)] = self.eps
        self.c_ = c
        self.r2_ = 0.0
        if self.objective == "soft-boundary":
            self.history_ = self._run_soft_boundary(X_fit, X_hold)
            return self
        trainer = _Trainer(
            self.epochs, self.batch_size, self.lr, self.weight_decay, self.patience, self.random_state, self.min_delta
        )
        self.history_ = trainer.run(self.model_, self._rows, X_fit, X_hold)
        return self

    def _run_soft_boundary(self, X_fit: torch.Tensor, X_hold: torch.Tensor) -> list[dict]:
        """Warm-up with the one-class objective, then the soft-boundary objective with R^2 updated after each epoch."""
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        gen = torch.Generator().manual_seed(self.random_state)
        history = []
        for epoch in range(1, self.epochs + 1):
            soft = epoch > self.warmup
            self.model_.train()
            perm = torch.randperm(len(X_fit), generator=gen)
            total = 0.0
            for i in range(0, len(X_fit), self.batch_size):
                batch = X_fit[perm[i : i + self.batch_size]]
                dist = self._rows(self.model_, batch)
                loss = self.r2_ + torch.relu(dist - self.r2_).mean() / self.nu if soft else dist.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += dist.detach().sum().item()
            if epoch >= self.warmup:
                self.r2_ = float(np.quantile(_batched(self.model_, X_fit, self._rows), 1 - self.nu))
            held_out = _batched(self.model_, X_hold, self._rows)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": total / len(X_fit),  # mean squared distance to c, comparable between objectives
                    "holdout_loss": float(held_out.mean()),
                    "r2": self.r2_,
                    "holdout_outside": float((held_out > self.r2_).mean()),
                }
            )
        return history

    def collapse_stats(self, X: np.ndarray) -> dict[str, float]:
        """How close the representation is to the trivial 'everything at c' solution (hypersphere collapse).

        Returns the norm of c, the mean distance ||phi(x) - c|| and the mean per-dimension standard deviation of phi(x)
        on ``X``, and their ratios to ||c||. Ratios near 0 mean that phi(x) hardly varies around c: the network has
        (almost) collapsed and the score is dominated by tiny differences.
        """
        emb = self.embed(X)
        c = self.c_.numpy()
        c_norm = float(np.linalg.norm(c))
        dist = float(np.linalg.norm(emb - c, axis=1).mean())
        spread = float(emb.std(axis=0).mean())
        return {
            "||c||": c_norm,
            "mean ||phi(x) - c||": dist,
            "mean std of phi(x) per dim": spread,
            "distance / ||c||": dist / c_norm,
            "std / mean |c_j|": spread / float(np.abs(c).mean()),
        }

    def embed(self, X: np.ndarray) -> np.ndarray:
        """Representations phi(x), e.g. to plot the hypersphere."""
        return _batched(self.model_, torch.as_tensor(np.asarray(X, dtype=np.float64)), lambda m, x: m(x))

    def score(self, X: np.ndarray) -> np.ndarray:
        return _batched(self.model_, torch.as_tensor(np.asarray(X, dtype=np.float64)), self._rows) - self.r2_
