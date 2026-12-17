"""Step 1: download the M5 data and the three pretrained forecasting models, at fixed revisions.

  python scripts/01_fetch.py            # data (~325 MB) and models (~1.6 GB)
  python scripts/01_fetch.py data       # only the data
  python scripts/01_fetch.py models     # only the models

M5 (Walmart) comes from a free copy on Hugging Face; the original is a Kaggle competition that
needs an account. `sales_train_evaluation.csv` already holds the last 28 days, so the
`sales_train_validation.csv` file (the same data without them) is not downloaded.
"""
import sys

from huggingface_hub import hf_hub_download, snapshot_download

from common import MODELS, RAW

# --- parameters -------------------------------------------------------------------------------
DATA_REPO = "kashif/M5"
DATA_REV = "849da4b68665cb20e6a904f7a5e2581093589483"
DATA_FILES = ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]
# -----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    which = sys.argv[1:] or ["data", "models"]
    if "data" in which:
        for name in DATA_FILES:
            p = hf_hub_download(DATA_REPO, name, repo_type="dataset", revision=DATA_REV,
                                local_dir=RAW)
            print("  ", p)
    if "models" in which:
        for key, (repo, rev) in MODELS.items():
            p = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors"])
            print("  ", key, p)
