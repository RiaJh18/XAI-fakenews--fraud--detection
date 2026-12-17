"""Download the public datasets into ./data.

LIAR (Wang, 2017) and the ULB/Worldline credit-card fraud dataset (Dal Pozzolo et al.).
If the credit-card mirror is unavailable, download creditcard.csv from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xai_detect.config import DATA_DIR  # noqa: E402

LIAR = "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/{}.tsv"
CC_ZIP = "https://raw.githubusercontent.com/stat432/credit-analysis/master/data-raw/creditcard.csv.zip"


def fetch(url: str) -> bytes:
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        out = DATA_DIR / f"liar_{split}.tsv"
        if not out.exists():
            out.write_bytes(fetch(LIAR.format(split)))
    cc = DATA_DIR / "creditcard.csv"
    if not cc.exists():
        try:
            with zipfile.ZipFile(io.BytesIO(fetch(CC_ZIP))) as z:
                name = next(n for n in z.namelist() if n.endswith("creditcard.csv"))
                cc.write_bytes(z.read(name))
        except Exception as e:  # noqa: BLE001
            print(f"Could not download credit-card data ({e}).\n"
                  "Get creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
                  f"and put it in {DATA_DIR}/")
            sys.exit(1)
    print("data ready in", DATA_DIR)


if __name__ == "__main__":
    main()
