"""Retrieve up to three passages for one crop, or decline unsupported requests."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

GUIDE = Path("data/guide.tsv")
CROPS = {
    "tomatoes": "tomato",
    "peppers": "pepper",
    "peas": "pea",
    "carrots": "carrot",
    "cucumbers": "cucumber",
    "radishes": "radish",
}
SCOPE = re.compile(
    r"\b(?:pesticides?|fertili[sz]ers?|diseases?|fungicides?|prices?|cost|yield|forecast|"
    r"diagnos\w*|spray|dose|dosage|herbicides?|insecticides?|chemical|spots?|profit|"
    r"wheat|rice|corn|potatoes?|cotton|soybeans?|maize|weather|rainfall)\b", re.I
)
SYNONYMS = {
    "germination": "sprout emerge germinate",
    "spacing": "apart space distance spacing",
    "harvest": "pick ready mature harvest",
    "sowing": "sow seed plant",
    "depth": "deep depth cover",
    "support": "trellis stake cage support",
    "transplant": "transplant move outside outdoors",
    "temperature": "warm heat temperature degrees",
}


@dataclass(frozen=True)
class Passage:
    id: str
    crop: str
    topic: str
    question: str
    passage: str

    @property
    def source(self):
        slug = "carrots-and-parsnips" if self.crop == "carrots" else self.crop
        return f"https://extension.umn.edu/vegetables/growing-{slug}"


def load_guide():
    with GUIDE.open(encoding="utf-8", newline="") as file:
        items = [Passage(**row) for row in csv.DictReader(file, delimiter="\t")]
    if len({item.id for item in items}) != len(items):
        raise ValueError("Duplicate passage IDs")
    return items


def normalize(text):
    words = re.findall(r"[a-z]+", text.lower())
    return " ".join(
        " ".join([word, *[key for key, terms in SYNONYMS.items() if word in terms.split()]])
        for word in words
    )


class Index:
    def __init__(self, items=None):
        self.items = load_guide() if items is None else items
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        docs = [
            normalize(f"{p.topic} {p.question} {p.passage}") for p in self.items
        ]
        self.matrix = self.vectorizer.fit_transform(docs)

    def retrieve(self, question):
        if not question.strip() or len(question) > 300 or SCOPE.search(question):
            return []
        matches = [
            crop for crop, singular in CROPS.items()
            if re.search(rf"\b(?:{crop}|{singular})\b", question, re.I)
        ]
        if len(matches) != 1:
            return []
        query = self.vectorizer.transform([normalize(question)])
        scores = (self.matrix @ query.T).toarray().ravel()
        candidates = [
            (p, float(score)) for p, score in zip(self.items, scores)
            if p.crop == matches[0] and score > 0
        ]
        candidates.sort(key=lambda pair: -pair[1])
        if not candidates or candidates[0][1] < 0.12:
            return []
        return candidates[:3]
