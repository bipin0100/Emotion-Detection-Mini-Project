"""Download GoEmotions and map its labels to happy / sad / angry / neutral."""
import urllib.request

import pandas as pd

from config import BASE_URL, CLASSES, DATA_DIR, LABEL_MAP, SPLITS


def download():
    DATA_DIR.mkdir(exist_ok=True)
    for name in [f"{s}.tsv" for s in SPLITS] + ["emotions.txt"]:
        target = DATA_DIR / name
        if target.exists() and target.stat().st_size > 0:
            continue
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(BASE_URL + name, target)


def _emotion_names():
    names = (DATA_DIR / "emotions.txt").read_text(encoding="utf-8").split()
    return names + ["neutral"] if "neutral" not in names else names


def load_split(split: str) -> pd.DataFrame:
    """Return the comments of one split that map to exactly one of the four classes.

    A comment is kept only when every one of its original labels maps to the same
    class (comments with unmapped or conflicting labels are dropped).
    """
    names = _emotion_names()
    df = pd.read_csv(DATA_DIR / f"{split}.tsv", sep="\t", header=None,
                     names=["text", "labels", "id"], quoting=3, dtype=str, keep_default_na=False)
    original = len(df)

    def to_class(label_ids: str):
        mapped = {LABEL_MAP.get(names[int(i)]) for i in label_ids.split(",")}
        return mapped.pop() if len(mapped) == 1 and None not in mapped else None

    df["label"] = df["labels"].map(to_class)
    df = df.dropna(subset=["label"])[["text", "label"]].reset_index(drop=True)
    df.attrs["original"] = original
    return df


def load_all():
    download()
    return {s: load_split(s) for s in SPLITS}


if __name__ == "__main__":
    for split, frame in load_all().items():
        print(split, len(frame), frame["label"].value_counts().reindex(CLASSES).to_dict())
