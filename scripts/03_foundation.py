"""Step 3: forecast with the three pretrained models, with no training on M5 (zero-shot).

  python scripts/03_foundation.py                         # all models, both periods (~2 h on CPU)
  python scripts/03_foundation.py chronos_bolt val        # one model, one period

Each series gets the last CONTEXT days before the period and nothing else: no prices, no
calendar, no other series. Each model returns the quantiles 0.1, 0.2, ..., 0.9 of each day.
Two point forecasts come from them, both clipped at zero:
  <model>          the mean of the nine quantiles (close to the expected sales)
  <model>_median   the median (quantile 0.5)
The median of a product that sells on few days is 0, so the median loses sales when the series
are added up; 05_evaluate.py compares both on validation.
Runs on CPU; the times in the README come from a 16-thread laptop.
"""
import sys
import time

import numpy as np
import torch

from common import FC, H, MODELS, OUT, PERIODS, load_sales, read_json, save_forecast, write_json

# --- parameters -------------------------------------------------------------------------------
CONTEXT = 512          # days of history given to each model
BATCH = 256
THREADS = 16
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# -----------------------------------------------------------------------------------------------


def chronos_forecaster(key):
    from chronos import BaseChronosPipeline
    repo, rev = MODELS[key]
    pipe = BaseChronosPipeline.from_pretrained(repo, revision=rev, device_map="cpu",
                                               dtype=torch.float32)

    def run(batch):
        q, _ = pipe.predict_quantiles([torch.tensor(b) for b in batch], prediction_length=H,
                                      quantile_levels=QUANTILES)
        if isinstance(q, list):                      # Chronos-2 returns one tensor per series
            q = torch.stack([t[0] for t in q])
        return q.reshape(len(batch), H, len(QUANTILES)).numpy()
    return run


def timesfm_forecaster():
    import timesfm
    repo, rev = MODELS["timesfm"]
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo, revision=rev)
    m.compile(timesfm.ForecastConfig(
        max_context=CONTEXT, max_horizon=128, per_core_batch_size=128, normalize_inputs=True,
        use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=True,
        fix_quantile_crossing=True))

    def run(batch):
        point, quant = m.forecast(horizon=H, inputs=list(batch))
        return quant[:, :, 1:10]                     # 0.1..0.9 (index 0 is the mean)
    return run


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    keys = [a for a in sys.argv[1:] if a in MODELS] or list(MODELS)
    periods = [a for a in sys.argv[1:] if a in PERIODS] or list(PERIODS)
    ids, y = load_sales()
    log_path = OUT / "foundation_log.json"
    log = read_json(log_path) if log_path.exists() else {}
    for key in keys:
        run = timesfm_forecaster() if key == "timesfm" else chronos_forecaster(key)
        for period in periods:
            start = PERIODS[period]
            ctx = y[:, start - 1 - CONTEXT: start - 1]
            out = np.zeros((len(y), H, len(QUANTILES)), np.float32)
            t0 = time.time()
            for i in range(0, len(y), BATCH):
                out[i:i + BATCH] = run(ctx[i:i + BATCH])
                if i % (BATCH * 20) == 0:
                    print(f"{key} {period} {i}/{len(y)} {time.time() - t0:.0f} s", flush=True)
            out = np.clip(out, 0, None)
            FC.mkdir(parents=True, exist_ok=True)
            np.save(FC / f"{key}_{period}_quantiles.npy", out.astype(np.float16))
            save_forecast(key, period, ids, out.mean(-1))
            save_forecast(f"{key}_median", period, ids, out[:, :, 4])
            log[f"{key}_{period}"] = {"seconds": round(time.time() - t0, 1), "context": CONTEXT}
            write_json(log_path, log)
            print(f"{key} {period} done in {time.time() - t0:.0f} s", flush=True)
