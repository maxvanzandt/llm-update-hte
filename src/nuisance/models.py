"""Arm-specific logistic nuisance regressions and shared text projections."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    ridge: float = 0.01
    width: int = 32
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    mmd_weight: float = 0.1

    def validate(self):
        for name in ("width", "epochs", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.batch_size < 2:
            raise ValueError("A projection batch must accommodate both arms")
        for name in ("ridge", "learning_rate", "weight_decay", "mmd_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not self.ridge or not self.learning_rate:
            raise ValueError("ridge and learning_rate must be positive")


def fold_features(matrix, benchmarks, train, valid):
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    onehot.fit(benchmarks[train, None])
    if matrix is None:
        return [(np.empty((len(idx), 0), dtype=np.float32), onehot.transform(benchmarks[idx, None]))
                for idx in (train, valid)]
    scale = StandardScaler().fit(matrix[train])
    return [(scale.transform(matrix[idx]), onehot.transform(benchmarks[idx, None])) for idx in (train, valid)]


def frozen(train, valid, a, y, settings):
    def design(features):
        text, benchmark = features
        return np.column_stack([text, benchmark, np.ones(len(text))])

    x, xv = design(train), design(valid)
    predictions = []
    for arm in (0, 1):
        xa, ya = x[a == arm], y[a == arm]

        def objective(w):
            logits = xa @ w
            loss = np.mean(np.logaddexp(0, logits) - ya * logits)
            grad = xa.T @ (expit(logits) - ya) / len(ya)
            return loss + settings.ridge * np.dot(w, w) / 2, grad + settings.ridge * w

        # Penalizing the intercept keeps the optimum finite for a constant-label arm.
        fit = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                       options={"maxiter": 500, "ftol": 1e-10, "gtol": 1e-7})
        if not fit.success:
            raise RuntimeError(f"Logistic optimization failed for arm {arm}: {fit.message}")
        predictions.append(expit(xv @ fit.x))
    return np.column_stack(predictions), {}


class Projection(nn.Module):
    def __init__(self, text_dim, benchmark_dim, width, outputs=2):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(text_dim, width), nn.Tanh())
        self.heads = nn.Linear(width + benchmark_dim, outputs)

    def forward(self, text, benchmark):
        z = self.project(text)
        return self.heads(torch.cat((z, benchmark), dim=1)), z


def mmd_squared(z, arms):
    # Biased squared MMD with linear kernel k(z,z') = z dot z'.
    diff = z[arms == 1].mean(dim=0) - z[arms == 0].mean(dim=0)
    return diff.square().sum()


def arm_batches(arms, batch_size, rng):
    # Exactly one visit per training prompt each epoch, both arms in every batch.
    groups = [rng.permutation(np.flatnonzero(arms == a)) for a in (0, 1)]
    n = min(math.ceil(len(arms) / batch_size), *(len(group) for group in groups))
    for halves in zip(*(np.array_split(group, n) for group in groups)):
        yield np.concatenate(halves)


def projected(train, valid, a, y, settings, seed, device, weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, benchmark = (torch.as_tensor(v, device=device) for v in train)
    arms = torch.as_tensor(a, dtype=torch.long, device=device)
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    net = Projection(x.shape[1], benchmark.shape[1], settings.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    for _ in range(settings.epochs):
        for idx in arm_batches(a, settings.batch_size, rng):
            i = torch.as_tensor(idx, device=device)
            logits, z = net(x[i], benchmark[i])
            arm = arms[i]
            factual = logits.gather(1, arm[:, None]).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(factual, labels[i])
            if weight:
                loss = loss + weight * mmd_squared(z, arm)
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    with torch.inference_mode():
        train_mmd = mmd_squared(net.project(x), arms).item()
        logits, _ = net(*(torch.as_tensor(v, device=device) for v in valid))
    return logits.sigmoid().cpu().numpy(), dict(
        mmd_weight=weight, train_mmd2=train_mmd, train_weighted_mmd2=weight * train_mmd
    )
