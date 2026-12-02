import re

OBJECT_ALIASES = {
    "cell phone": "phone", "cellphone": "phone", "telephone": "phone", "phone": "phone", "key": "key", "keys": "key", "book": "book", "bottle": "bottle", "wallet": "wallet", "laptop": "laptop", "bag": "bag", "glasses": "glasses"
}

LOCATIONS = [
    "living room", "bedroom", "bathroom", "kitchen", "office", "school", "garden", "drawer", "cabinet", "table", "desk", "shelf", "train", "bus", "car", "home"
]

TRANSFER_VERBS = (r"\b(move\w*|carry|carried|bring|brought|take|took|" r"transport\w*|put|placed|drive|drove|travel\w*|pick(ed)?\s+up)\b")


def split_sentences(story):
    if isinstance(story, str):
        story = re.split(r"(?<=[.!?])\s+|\n+", story.strip())

    sentences = []
    for sentence in story:
        sentence = str(sentence).strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def find_objects(sentence):
    objects = set()
    sentence = sentence.lower()
    for name in OBJECT_ALIASES:
        if re.search(r"\b" + name + r"\b", sentence):
            objects.add(OBJECT_ALIASES[name])
    return objects


def find_locations(sentence):
    locations = set()
    sentence = sentence.lower()
    for location in LOCATIONS:
        pattern = (r"\b(in|inside|at|on|onto|into|to|under|behind|near)\s+"
                   r"((the|a|an)\s+)?" + location + r"\b")
        if re.search(pattern, sentence):
            locations.add(location)
    return locations


def extract_location_facts(sentences):
    facts = []
    for i in range(len(sentences)):
        objects = find_objects(sentences[i])
        locations = find_locations(sentences[i])
        for obj in sorted(objects):
            for location in sorted(locations):
                facts.append({"sentence_index": i, "object_name": obj,
                              "location": location, "sentence": sentences[i]})
    return facts


def detect_contradictions(story):
    sentences = split_sentences(story)
    facts = extract_location_facts(sentences)
    pairs = set()

    for first in facts:
        for second in facts:
            i = first["sentence_index"]
            j = second["sentence_index"]
            if i >= j:
                continue
            if first["object_name"] != second["object_name"]:
                continue
            if first["location"] == second["location"]:
                continue

            later_sentence = sentences[j].lower()
            obj = second["object_name"]
            if re.search(TRANSFER_VERBS, later_sentence):
                if re.search(r"\b" + obj + r"\b", later_sentence):
                    continue

            pairs.add((i, j))

    return {
        "has_contradiction": bool(pairs),
        "conflicting_pairs": sorted(pairs),
        "sentences": sentences,
        "facts": facts
    }


def main():
    print("Object-Location Contradiction Checker")
    first_sentence = input("Sentence 1: ").strip()
    second_sentence = input("Sentence 2: ").strip()

    if not first_sentence or not second_sentence:
        print("Please enter both sentences.")
        return

    result = detect_contradictions([first_sentence, second_sentence])
    if result["has_contradiction"]:
        print("\nPOTENTIAL CONTRADICTION DETECTED")
        for i, j in result["conflicting_pairs"]:
            print(f"Sentence {i + 1} conflicts with Sentence {j + 1}.")
    else:
        print("\nNO CONTRADICTION DETECTED")


if __name__ == "__main__":
    main()
