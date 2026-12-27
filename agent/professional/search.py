"""Search in the rules of the shop (RAG). Each found part has a source, so every answer can be checked.

BM25 looks for words and needs no model. It is a strong start for some hundred texts. With many texts, or with several
languages, add embeddings and a vector database such as Chroma, pgvector or Redis, and compare both with recall_at below.
"""
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

SMALL = {"a", "an", "the", "is", "are", "i", "my", "of", "in", "to", "for", "and", "or", "do", "does", "how", "what", "when", "can", "it", "you", "with", "will", "on", "have"}


def words(text):
    """return, returns and returned become the same word."""
    return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in SMALL]


class Rules:
    def __init__(self, folder=Path(__file__).parent / "policy"):
        self.parts = []
        for path in sorted(folder.glob("*.md")):
            title, *sections = path.read_text(encoding="utf-8").split("\n## ")
            for section in sections:
                name, text = section.split("\n", 1)
                self.parts.append({"source": f"{path.stem}#{name.strip().lower().replace(' ', '-')}", "text": text.strip(), "all": f"{title} {name} {text}"})
        self.index = BM25Okapi([words(p["all"]) for p in self.parts])

    def find(self, question, count=3):
        scores = self.index.get_scores(words(question))
        order = sorted(range(len(self.parts)), key=lambda n: -scores[n])[:count]
        return [{"source": self.parts[n]["source"], "text": self.parts[n]["text"]} for n in order if scores[n] > 0]


def recall_at(rules, questions, count):
    """In how many questions is the right part among the first ones? Without it, no language model can answer well."""
    return sum(right in [p["source"] for p in rules.find(q, count)] for q, right in questions) / len(questions)


if __name__ == "__main__":
    import json
    questions = [(q["ask"], q["source"]) for q in map(json.loads, (Path(__file__).parent / "questions.jsonl").read_text(encoding="utf-8").splitlines())]
    rules = Rules()
    for count in (1, 3):
        print(f"Right part among the first {count}: {recall_at(rules, questions, count):.0%} of {len(questions)} questions")
    for question, right in questions:
        if right not in [p["source"] for p in rules.find(question)]:
            print(f"not found: {question}")
