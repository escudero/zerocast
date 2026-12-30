"""Train compact neural forecasters and a sales-only tree control on M5.

python scripts/07_challengers.py
Run after 01_fetch.py and 04_lightgbm.py. No pretrained weights needed.
"""

import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import H, SEED, PERIODS, OUT, load_sales, save_forecast, write_json

LOOKBACK = 112
BATCH = 256
STEPS = 1200
THREADS = 3
WINDOWS = 365
NAMES = ["nbeats", "nhits", "patchtst", "lgb_sales"]


class ResidualStack(nn.Module):
    """Generic N-BEATS blocks or N-HiTS blocks with pooling and interpolation."""

    def __init__(self, multiscale):
        super().__init__()
        self.strides = [7, 2, 1] if multiscale else [1, 1, 1]
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(LOOKBACK // stride, 128),
                    nn.ReLU(),
                    nn.Linear(128, 128),
                    nn.ReLU(),
                    nn.Linear(128, LOOKBACK + H // stride),
                )
                for stride in self.strides
            ]
        )

    def forward(self, residual):
        forecast = 0
        for stride, block in zip(self.strides, self.blocks):
            pooled = residual.unfold(1, stride, stride).amax(-1) if stride > 1 else residual
            out = block(pooled)
            residual = residual - out[:, :LOOKBACK]
            knots = out[:, LOOKBACK:]
            if stride > 1:
                knots = F.interpolate(knots[:, None], size=H, mode="linear", align_corners=True)[
                    :, 0
                ]
            forecast = forecast + knots
        return forecast


class PatchTransformer(nn.Module):
    """Channel-independent PatchTST variant: 15 overlapping fortnight tokens."""

    def __init__(self):
        super().__init__()
        count = (LOOKBACK - 14) // 7 + 1
        self.project = nn.Linear(14, 32)
        self.position = nn.Parameter(torch.randn(count, 32) * 0.02)
        self.encoder = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    32, 4, 64, dropout=0.1, activation="gelu", batch_first=True
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(count * 32, H)

    def forward(self, x):
        tokens = self.project(x.unfold(1, 14, 7)) + self.position
        return self.head(self.encoder(tokens).flatten(1))


def normalize(x):
    mean = x.mean(1, keepdim=True)
    scale = x.std(1, keepdim=True).clamp_min(0.5)
    return (x - mean) / scale, mean, scale


def neural(name, history):
    torch.manual_seed(SEED)
    model = PatchTransformer() if name == "patchtst" else ResidualStack(name == "nhits")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=0.00005)
    windows = torch.from_numpy(history).unfold(1, LOOKBACK + H, 1)[:, -WINDOWS:]
    for _ in range(STEPS):
        batch = windows[torch.randint(len(history), (BATCH,)), torch.randint(WINDOWS, (BATCH,))]
        x, mean, scale = normalize(batch[:, :LOOKBACK])
        target = (batch[:, LOOKBACK:] - mean) / scale
        optimizer.zero_grad()
        loss = F.mse_loss(model(x), target)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        output = []
        for batch in torch.from_numpy(history[:, -LOOKBACK:]).split(BATCH):
            x, mean, scale = normalize(batch)
            output.append((model(x) * scale + mean).clamp_min(0))
        return torch.cat(output).numpy()


def features(x):
    # For each horizon, align recent observations with the target weekday.
    weeks = x.reshape(-1, LOOKBACK // 7, 7)
    days = np.arange(H) % 7
    columns = [weeks[:, -i, days] for i in range(1, 5)]
    for n in [4, 8, 16]:
        columns.append(weeks[:, -n:].mean(1)[:, days])
    for n in [7, 28, 56, 112]:
        columns.append(np.broadcast_to(x[:, -n:].mean(1, keepdims=True), (len(x), H)))
    columns.append(np.broadcast_to(np.arange(H, dtype=np.float32), (len(x), H)))
    return np.stack(columns, axis=-1).reshape(len(x) * H, -1)


def tree(history):
    import lightgbm as lgb

    rng = np.random.default_rng(SEED)
    windows = np.lib.stride_tricks.sliding_window_view(history, LOOKBACK + H, axis=1)[:, -WINDOWS:]
    sample = windows[rng.integers(len(history), size=50000), rng.integers(WINDOWS, size=50000)]
    ds = lgb.Dataset(features(sample[:, :LOOKBACK]), label=sample[:, LOOKBACK:].ravel())
    model = lgb.train(
        dict(
            objective="tweedie",
            tweedie_variance_power=1.1,
            num_leaves=63,
            learning_rate=0.06,
            min_data_in_leaf=100,
            seed=SEED,
            num_threads=THREADS,
            verbosity=-1,
        ),
        ds,
        156,
    )
    return model.predict(features(history[:, -LOOKBACK:]), num_threads=THREADS).reshape(-1, H)


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    ids, y = load_sales()
    log = {}
    for period, start in PERIODS.items():
        hist = np.ascontiguousarray(y[:, start - 1 - (LOOKBACK + H + WINDOWS - 1) : start - 1])
        for name in NAMES:
            t = time.monotonic()
            pred = tree(hist) if name == "lgb_sales" else neural(name, hist)
            assert pred.shape == (len(ids), H) and np.isfinite(pred).all() and pred.min() >= 0
            save_forecast(name, period, ids, pred)
            log[f"{name}_{period}"] = round(time.monotonic() - t, 1)
            write_json(OUT / "challenger_seconds.json", log)
            print(period, name, log[f"{name}_{period}"], "seconds", flush=True)
