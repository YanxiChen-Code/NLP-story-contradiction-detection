"""it only looks for a small set of object names
and location phrases. It is a first prototype, not a general story-understanding
system.

Run:
    python3 mvp.py

The program asks you to enter two sentences and reports whether the
current rule-based detector finds an object-location contradiction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


# Add terms here as the prototype grows. Aliases map to one canonical object.
OBJECT_ALIASES = {
    "cell phone": "phone",
    "cellphone": "phone",
    "telephone": "phone",
    "phone": "phone",
    "key": "key",
    "keys": "key",
    "book": "book",
    "bottle": "bottle",
    "wallet": "wallet",
    "laptop": "laptop",
    "bag": "bag",
    "glasses": "glasses",
}

# The location phrases are intentionally limited to common, explicit locations.
LOCATIONS = {
    "living room": "living room",
    "bedroom": "bedroom",
    "bathroom": "bathroom",
    "kitchen": "kitchen",
    "office": "office",
    "school": "school",
    "garden": "garden",
    "drawer": "drawer",
    "cabinet": "cabinet",
    "table": "table",
    "desk": "desk",
    "shelf": "shelf",
    "train": "train",
    "bus": "bus",
    "car": "car",
    "home": "home",
}

# If the later sentence explicitly describes transferring the object, this
# simple baseline does not treat the two locations as a contradiction.
TRANSFER_VERBS = re.compile(
    r"\b(?:move\w*|carry|carried|bring|brought|take|took|transport\w*|"
    r"put|placed|drive|drove|travel\w*|pick(?:ed)?\s+up)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LocationFact:
    sentence_index: int  # zero-based index
    object_name: str
    location: str
    sentence: str


def split_sentences(story: str | Iterable[str]) -> list[str]:
    """Split a story into sentences; also accepts an existing list of sentences."""
    if not isinstance(story, str):
        return [str(sentence).strip() for sentence in story if str(sentence).strip()]

    cleaned = story.strip()
    if not cleaned:
        return []

    # Splits on sentence-ending punctuation or line breaks.
    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _find_objects(sentence: str) -> set[str]:
    found: set[str] = set()
    text = sentence.lower()
    # Match longer aliases first, so "cell phone" is recognized as one phrase.
    for alias, canonical in sorted(
        OBJECT_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if re.search(rf"\b{re.escape(alias)}\b", text):
            found.add(canonical)
    return found


def _find_locations(sentence: str) -> set[str]:
    found: set[str] = set()
    text = sentence.lower()
    for phrase, canonical in sorted(
        LOCATIONS.items(), key=lambda item: len(item[0]), reverse=True
    ):
        # Examples: "at home", "in the kitchen", "on a train".
        pattern = (
            rf"\b(?:in|inside|at|on|onto|into|to|under|behind|near)\s+"
            rf"(?:(?:the|a|an)\s+)?{re.escape(phrase)}\b"
        )
        if re.search(pattern, text):
            found.add(canonical)
    return found


def extract_location_facts(sentences: list[str]) -> list[LocationFact]:
    """Extract simple object-location facts from each sentence.

    Limitation: if a sentence mentions multiple objects and locations, this
    beginner baseline may associate each mentioned object with each location.
    """
    facts: list[LocationFact] = []
    for index, sentence in enumerate(sentences):
        objects = _find_objects(sentence)
        locations = _find_locations(sentence)
        for obj in sorted(objects):
            for location in sorted(locations):
                facts.append(LocationFact(index, obj, location, sentence))
    return facts


def detect_contradictions(story: str | Iterable[str]) -> dict[str, object]:
    """Return a yes/no prediction and conflicting sentence pairs.

    Pair indices in the returned result are zero-based to make later comparison
    with dataset annotations easier. The printed demo also shows human-readable
    one-based sentence numbers.
    """
    sentences = split_sentences(story)
    facts = extract_location_facts(sentences)
    pairs: set[tuple[int, int]] = set()

    for first in facts:
        for second in facts:
            if second.sentence_index <= first.sentence_index:
                continue
            if first.object_name != second.object_name:
                continue
            if first.location == second.location:
                continue

            later_sentence = sentences[second.sentence_index]
            # A simple safeguard for explicit movement in the later sentence.
            if TRANSFER_VERBS.search(later_sentence) and re.search(
                rf"\b{re.escape(second.object_name)}\b", later_sentence, re.IGNORECASE
            ):
                continue

            pairs.add((first.sentence_index, second.sentence_index))

    ordered_pairs = sorted(pairs)
    return {
        "has_contradiction": bool(ordered_pairs),
        "conflicting_pairs": ordered_pairs,
        "sentences": sentences,
        "facts": facts,
    }


def main() -> None:
    print("Object-Location Contradiction Checker")
    print("Enter two sentences. The program checks whether the same known object")
    print("is described at two different known locations.\n")

    first_sentence = input("Sentence 1: ").strip()
    second_sentence = input("Sentence 2: ").strip()

    if not first_sentence or not second_sentence:
        print("Please enter both sentences.")
        return

    result = detect_contradictions([first_sentence, second_sentence])

    if result["has_contradiction"]:
        print("\nCONTRADICTION DETECTED")
        print("Sentence 1 conflicts with Sentence 2.")
    else:
        print("\nNO CONTRADICTION DETECTED")
        print("The current rules did not find an object-location conflict.")


if __name__ == "__main__":
    main()
