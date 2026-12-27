"""Word-lexicon baseline (Section IV-D of the proposal).

Counts words linked to happy / sad / angry and returns the most frequent emotion,
or "neutral" when no lexicon word appears. It has no training step and no negation
handling, which is exactly why it makes a useful minimum score for the ML models.

If the NRC Emotion Lexicon file (NRC-Emotion-Lexicon-Wordlevel-v0.92.txt) is placed in
data/, it is used automatically. Otherwise a small built-in lexicon is used.
"""
from pathlib import Path

from config import DATA_DIR
from preprocessing import preprocess_tokens

NRC_FILE = DATA_DIR / "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"
NRC_TO_CLASS = {"joy": "happy", "sadness": "sad", "anger": "angry"}

BUILTIN = {
    "happy": """happy happiness joy joyful glad delighted delight cheerful pleased love lovely loved
        wonderful great amazing awesome fantastic excellent good best beautiful brilliant proud
        pride thank thanks grateful gratitude excited exciting celebrate celebration congratulation
        congrats win victory success smile laugh fun funny enjoy enjoyable blessed lucky hope
        hopeful proud relief relieved perfect sweet kind adore cute yay hurray emohappy""".split(),
    "sad": """sad sadness unhappy sorrow grief grieve cry tears miss lonely alone depressed depressing
        heartbroken hurt pain painful loss lose lost mourn regret sorry disappointed disappointing
        disappointment gloomy miserable upset hopeless empty tragic tragedy sob weep unfortunately
        passed funeral die death dead emosad""".split(),
    "angry": """angry anger furious fury mad rage hate hatred annoy annoying annoyed irritate irritating
        irritated disgusting disgust terrible awful horrible worst stupid idiot ridiculous unacceptable
        outrageous frustrate frustrating frustrated sick tired rude liar lie cheat blame shame
        damn hell trash useless pathetic jerk insult offend disrespect""".split(),
}


def _load_nrc(path: Path):
    lex = {c: set() for c in NRC_TO_CLASS.values()}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == 3 and parts[1] in NRC_TO_CLASS and parts[2] == "1":
                lex[NRC_TO_CLASS[parts[1]]].add(parts[0])
    return lex


class LexiconClassifier:
    name = "Lexicon baseline"

    def __init__(self):
        if NRC_FILE.exists():
            self.lexicon = _load_nrc(NRC_FILE)
            self.source = "NRC Emotion Lexicon"
        else:
            self.lexicon = {k: set(v) for k, v in BUILTIN.items()}
            self.source = "built-in word lists"

    def predict_one(self, text: str) -> str:
        tokens = preprocess_tokens(text, remove_stop=False)
        counts = {c: sum(t in words for t in tokens) for c, words in self.lexicon.items()}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else "neutral"

    def predict(self, texts):
        return [self.predict_one(t) for t in texts]
