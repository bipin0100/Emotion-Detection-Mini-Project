"""Late fusion of the text prediction and the live facial expression.

The browser reads the face with a small neural network (face-api.js) and sends the averaged
probabilities of seven expressions. This module maps them to the project's four classes and
combines them with the text probabilities.

Mapping of the seven face expressions to the four classes
    happy      <- happy
    sad        <- sad
    angry      <- angry + disgusted
    neutral    <- neutral + surprised + fearful   (fear and surprise are out of scope, see proposal)

Fusion rule
    final = (1 - w) * text + w * face
where w = face_weight * (1 - 0.5 * P(face is neutral)).
A blank face says little about the feeling, so the face counts for less as its neutral
probability rises. face_weight (0 to 1) is set with the slider on the page; the default is 0.5.
"""
from __future__ import annotations

from config import CLASSES

FACE_TO_CLASS = {
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "disgusted": "angry",
    "neutral": "neutral",
    "surprised": "neutral",
    "fearful": "neutral",
}
FACE_KEYS = tuple(FACE_TO_CLASS)
NEUTRAL_DISCOUNT = 0.5


def face_to_classes(expressions: dict) -> dict:
    """Map seven expression probabilities to the four project classes (sums to 1)."""
    mapped = {c: 0.0 for c in CLASSES}
    for key, cls in FACE_TO_CLASS.items():
        mapped[cls] += max(0.0, float(expressions.get(key, 0.0)))
    total = sum(mapped.values())
    if total <= 0:
        raise ValueError("The face expressions did not contain any probabilities.")
    return {c: v / total for c, v in mapped.items()}


def effective_face_weight(face_weight: float, face_probs: dict) -> float:
    w = min(1.0, max(0.0, float(face_weight)))
    return w * (1.0 - NEUTRAL_DISCOUNT * face_probs["neutral"])


def fuse(text_probs: dict | None, face_probs: dict | None, face_weight: float = 0.5):
    """Return (final_probabilities, weight_used_for_face)."""
    if text_probs is None and face_probs is None:
        raise ValueError("Nothing to fuse.")
    if face_probs is None:
        return dict(text_probs), 0.0
    if text_probs is None:
        return dict(face_probs), 1.0
    w = effective_face_weight(face_weight, face_probs)
    final = {c: (1 - w) * text_probs[c] + w * face_probs[c] for c in CLASSES}
    return final, w
