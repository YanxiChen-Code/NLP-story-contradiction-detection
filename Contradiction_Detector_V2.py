"""Version 2: a small rule-based story contradiction detector.

Based on the team's Contradiction_Detector_V1.py. The new rules and examples
are written for this project.
The general idea of tracking entity states is discussed in the proposal
(see Dalvi et al., 2018, https://aclanthology.org/N18-1144/).

Run: python3 Contradiction_Detector_V2.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


# Part 1: Extend the small dictionaries from Version 1.
OBJECT_ALIASES = {
    "cell phone": "phone", "cellphone": "phone", "telephone": "phone",
    "phone": "phone", "key": "key", "keys": "key", "book": "book",
    "bottle": "bottle", "wallet": "wallet", "laptop": "laptop", "bag": "bag",
    "glasses": "glasses", "cup": "cup", "glass": "glass", "door": "door",
    "window": "window", "box": "box", "plate": "plate", "bowl": "bowl",
    "shirt": "shirt", "towel": "towel", "paper": "paper", "computer": "computer",
    "lamp": "lamp", "oven": "oven", "radio": "radio", "toy": "toy",
    "ball": "ball", "umbrella": "umbrella", "knife": "knife", "pen": "pen",
    "clock": "clock", "chair": "chair", "shoe": "shoe", "shoes": "shoe",
    "kettle": "kettle", "water bottle": "bottle", "notebook": "notebook",
}

LOCATIONS = {
    "living room", "bedroom", "bathroom", "kitchen", "office", "school",
    "garden", "drawer", "cabinet", "table", "desk", "shelf", "train",
    "bus", "car", "home", "park", "garage", "store", "restaurant", "fridge",
    "refrigerator", "sink", "counter", "floor", "backpack", "closet", "shed",
}

# Each property has two opposite values. Different properties do not conflict.
STATE_GROUPS = {
    "condition": ("broken", "intact"),
    "openness": ("open", "closed"),
    "wetness": ("wet", "dry"),
    "contents": ("empty", "full"),
    "cleanliness": ("clean", "dirty"),
}

# Explicit actions can legally change an object's state.
# Each entry contains: action pattern, property name, resulting value.
STATE_CHANGES = [
    (r"breaks?|broke|shatters?|shattered", "condition", "broken"),
    (r"repairs?|repaired|fixes|fix|fixed", "condition", "intact"),
    (r"opens?|opened", "openness", "open"),
    (r"closes?|closed|shuts?|shut", "openness", "closed"),
    (r"dries|dry|dried", "wetness", "dry"),
    (r"wets?|wetted|soaks?|soaked", "wetness", "wet"),
    (r"fills?|filled", "contents", "full"),
    (r"empties|empty|emptied", "contents", "empty"),
    (r"cleans?|cleaned|washes|wash|washed", "cleanliness", "clean"),
    (r"dirties|dirty|dirtied", "cleanliness", "dirty"),
]

MOVE_ACTIONS = (r"moves?|moved|carries|carry|carried|brings?|brought|"
                r"takes?|took|puts?|placed|places?|place|left|leaves?|"
                r"transports?|transported|pick(?:s|ed)?\s+up")

# Skip obvious negated, hypothetical or planned events for now.
UNCERTAIN = re.compile(
    r"\b(?:not|never|if|might|could|would|will|should|wanted|planned)\b|n['’]t\b",
    re.IGNORECASE,
)


def alternatives(words):
    """Make a regex from words, matching longer phrases first."""
    return "|".join(re.escape(word) for word in sorted(words, key=lambda w: (-len(w), w)))


OBJECT_PATTERN = re.compile(r"\b(?:" + alternatives(OBJECT_ALIASES) + r")\b")
LOCATION_PATTERN = re.compile(
    r"\b(in|inside|at|on|onto|into|to|under|behind|near|from)\s+"
    r"(?:(?:the|a|an|his|her|my|their)\s+)?(" + alternatives(LOCATIONS) + r")\b"
)


@dataclass(frozen=True)
class Fact:
    sentence_index: int
    object_name: str
    property_name: str  # location, condition, openness, etc.
    value: str          # kitchen, broken, open, etc.
    is_change: bool = False


def split_sentences(story: str | Iterable[str]) -> list[str]:
    """Use V1's splitter for typed input; preserve dataset sentence indices."""
    if not isinstance(story, str):
        return [str(sentence).strip() for sentence in story]
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", story.strip())
            if part.strip()]


def extract_facts(sentence: str, index: int) -> list[Fact]:
    """Extract only simple facts about one known object per sentence."""
    text = sentence.lower()
    if UNCERTAIN.search(text):
        return []

    matches = list(OBJECT_PATTERN.finditer(text))
    objects = {OBJECT_ALIASES[m.group()] for m in matches}
    # V1 matched every object to every location. Skip ambiguous cases in V2.
    if len(objects) != 1:
        return []
    obj = next(iter(objects))
    aliases = alternatives(a for a, name in OBJECT_ALIASES.items() if name == obj)
    noun = r"\b(?:" + aliases + r")\b"
    determiner = r"(?:(?:the|a|an|his|her|my|their|our|its)\s+)?"

    # For action rules, the verb must directly precede the named object
    # (optionally separated by a determiner), not just appear anywhere.
    def action_matches(actions):
        return re.search(r"\b(?:" + actions + r")\s+" + determiner + noun, text)

    facts = []
    # Part 2: Location and explicit movement.
    moving = bool(action_matches(MOVE_ACTIONS))
    locations = list(LOCATION_PATTERN.finditer(text))
    destinations = {m.group(2) for m in locations if m.group(1) != "from"}
    destinations = {"fridge" if loc == "refrigerator" else loc for loc in destinations}
    if len(destinations) == 1 and (moving or len(locations) == 1):
        facts.append(Fact(index, obj, "location", next(iter(destinations)), moving))
    elif moving:
        # The object moved, but we do not know its new location.
        # An empty value tells the tracker to forget the previous location.
        facts.append(Fact(index, obj, "location", "", True))

    # Part 3: Recognize a few explicit state descriptions and state changes.
    # Example: "The cup was empty" or "She filled the cup".
    for prop, values in STATE_GROUPS.items():
        change = next((value for action, name, value in STATE_CHANGES
                       if name == prop and action_matches(action)), None)
        if change is not None:
            facts.append(Fact(index, obj, prop, change, True))
            continue
        pattern = (noun + r"\s+(?:is|was|were|are|remains?|remained)\s+"
                   r"(?:still\s+)?(" + alternatives(values) + r")\b")
        state = re.search(pattern, text)
        if state:
            facts.append(Fact(index, obj, prop, state.group(1)))
    return facts


def detect_contradictions(story: str | Iterable[str]) -> dict[str, object]:
    """Remember the latest known value of each object's property."""
    sentences = split_sentences(story)
    # Example key: ("phone", "location"); value: the most recent Fact.
    memory = {}
    facts = []
    pairs = set()
    reasons = []

    for index, sentence in enumerate(sentences):
        for fact in extract_facts(sentence, index):
            facts.append(fact)
            key = (fact.object_name, fact.property_name)
            previous = memory.get(key)

            if not fact.value:  # Movement with unknown destination.
                memory.pop(key, None)
                continue

            # A different value is suspicious unless an explicit change explains it.
            if (previous and previous.sentence_index < index
                    and previous.value != fact.value and not fact.is_change):
                pair = (previous.sentence_index, index)
                pairs.add(pair)
                reasons.append((pair, fact.object_name, fact.property_name,
                                previous.value, fact.value))

            # Update memory even after a suspected conflict, so the next sentence
            # is compared with the most recent assertion, not every old one.
            memory[key] = fact

    return {
        "has_contradiction": bool(pairs),
        "conflicting_pairs": sorted(pairs),  # zero-based, same as V1
        "sentences": sentences,
        "facts": facts,
        "reasons": reasons,
    }


def main() -> None:
    print("Story Contradiction Checker - Version 2")
    print("Enter one sentence per line. Press Enter on an empty line to finish.\n")
    sentences = []
    while True:
        sentence = input(f"Sentence {len(sentences) + 1}: ").strip()
        if not sentence:
            break
        sentences.append(sentence)
    if len(sentences) < 2:
        print("Please enter at least two sentences.")
        return

    result = detect_contradictions(sentences)
    print("\nExtracted facts:")
    for fact in result["facts"]:
        print(f"  S{fact.sentence_index + 1}: {fact.object_name} / "
              f"{fact.property_name} = {fact.value or 'unknown'}"
              + (" (explicit change)" if fact.is_change else ""))

    if result["has_contradiction"]:
        print("\nPOTENTIAL CONTRADICTION DETECTED")
        for (i, j), obj, prop, old, new in result["reasons"]:
            print(f"Sentence {i + 1}: {sentences[i]}")
            print(f"Sentence {j + 1}: {sentences[j]}")
            print(f"Reason: {obj}'s {prop} changes from {old} to {new}.\n")
    else:
        print("\nNO CONTRADICTION DETECTED BY THE CURRENT RULES")


if __name__ == "__main__":
    main()
