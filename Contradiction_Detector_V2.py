"""Track object locations and physical states in short stories.
State tracking background: Dalvi et al. (2018), https://aclanthology.org/N18-1144/
"""

import re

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

LOCATIONS = [
    "living room", "bedroom", "bathroom", "kitchen", "office", "school", "garden", "drawer", "cabinet", "table", "desk", "shelf", "train", "bus", "car", "home", "park", "garage", "store", "restaurant", "fridge", "refrigerator", "sink", "counter", "floor", "backpack", "closet", "shed",
]

STATE_GROUPS = {
    "condition": ("broken", "intact"), "openness": ("open", "closed"), "wetness": ("wet", "dry"), "contents": ("empty", "full"), "cleanliness": ("clean", "dirty"),
}

STATE_CHANGES = [
    (["break", "breaks", "broke", "shatter", "shatters", "shattered"], "condition", "broken"),
    (["repair", "repairs", "repaired", "fix", "fixes", "fixed"], "condition", "intact"),
    (["open", "opens", "opened"], "openness", "open"),
    (["close", "closes", "closed", "shut", "shuts"], "openness", "closed"),
    (["dries", "dry", "dried"], "wetness", "dry"),
    (["wet", "wets", "wetted", "soak", "soaks", "soaked"], "wetness", "wet"),
    (["fill", "fills", "filled"], "contents", "full"),
    (["empties", "empty", "emptied"], "contents", "empty"),
    (["clean", "cleans", "cleaned", "wash", "washes", "washed"], "cleanliness", "clean"),
    (["dirties", "dirty", "dirtied"], "cleanliness", "dirty"),
]

MOVE_ACTIONS = [
    "move", "moves", "moved", "carry", "carries", "carried", "bring", "brings", "brought", "take", "takes", "took", "put", "puts", "placed", "place", "places", "left", "leave", "leaves", "transport", "transports", "transported", "pick up", "picks up", "picked up"
]

UNCERTAIN_WORDS = ["not", "never", "if", "might", "could", "would", "will", "should", "wanted", "planned"]
PREPOSITIONS = ["in", "inside", "at", "on", "onto", "into", "to", "under", "behind", "near", "from"]
LOCATION_DETERMINERS = ["the", "a", "an", "his", "her", "my", "their"]
DETERMINERS = LOCATION_DETERMINERS + ["our", "its"]
LINKING_VERBS = ["is", "was", "were", "are", "remain", "remains", "remained"]


def split_sentences(story):
    if not isinstance(story, str):
        return [str(sentence).strip() for sentence in story]

    sentences = []
    current = ""
    for char in story.strip():
        if char == "\n" or (char.isspace() and current.endswith((".", "!", "?"))):
            if current.strip():
                sentences.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        sentences.append(current.strip())
    return sentences


def tokenize(sentence):
    text = sentence.lower().replace("’", "'")
    return re.findall(r"\w+|[^\w\s]", text)


def is_uncertain(words):
    for i in range(len(words)):
        if words[i] in UNCERTAIN_WORDS:
            return True
        if words[i].endswith("n") and words[i+1:i+3] == ["'", "t"]:
            return True
    return False


def phrase_at(words, i, phrase):
    parts = phrase.split()
    return words[i:i + len(parts)] == parts


def find_objects(words):
    objects = []
    names = sorted(OBJECT_ALIASES, key=len, reverse=True)
    i = 0
    while i < len(words):
        for name in names:
            if phrase_at(words, i, name):
                obj = OBJECT_ALIASES[name]
                if obj not in objects:
                    objects.append(obj)
                i += len(name.split())
                break
        else:
            i += 1
    return objects


def find_locations(words):
    locations = []
    i = 0
    while i < len(words):
        if words[i] in PREPOSITIONS:
            start = i + 1
            if start < len(words) and words[start] in LOCATION_DETERMINERS:
                start += 1
            for location in LOCATIONS:
                if phrase_at(words, start, location):
                    locations.append((words[i], location))
                    i = start + len(location.split()) - 1
                    break
        i += 1
    return locations


def make_fact(index, obj, prop, value, is_change=False):
    return {
        "sentence_index": index,
        "object_name": obj,
        "property_name": prop,
        "value": value,
        "is_change": is_change
    }


def action_matches(words, actions, aliases):
    for i in range(len(words)):
        for action in actions:
            if phrase_at(words, i, action):
                start = i + len(action.split())
                if start < len(words) and words[start] in DETERMINERS:
                    start += 1
                for name in aliases:
                    if phrase_at(words, start, name):
                        return True
    return False


def find_state(words, aliases, values):
    for i in range(len(words)):
        for name in aliases:
            if phrase_at(words, i, name):
                start = i + len(name.split())
                if start < len(words) and words[start] in LINKING_VERBS:
                    start += 1
                    if start < len(words) and words[start] == "still":
                        start += 1
                    if start < len(words) and words[start] in values:
                        return words[start]
    return None


def extract_facts(sentence, index):
    words = tokenize(sentence)
    if is_uncertain(words):
        return []

    objects = find_objects(words)
    if len(objects) != 1:
        return []
    obj = objects[0]
    aliases = [name for name in OBJECT_ALIASES if OBJECT_ALIASES[name] == obj]

    facts = []
    moving = action_matches(words, MOVE_ACTIONS, aliases)
    locations = find_locations(words)
    destinations = []
    for preposition, location in locations:
        if preposition == "from":
            continue
        if location == "refrigerator":
            location = "fridge"
        if location not in destinations:
            destinations.append(location)

    if len(destinations) == 1 and (moving or len(locations) == 1):
        facts.append(make_fact(index, obj, "location", destinations[0], moving))
    elif moving:
        facts.append(make_fact(index, obj, "location", "", True))

    for prop in STATE_GROUPS:
        change = None
        for actions, name, value in STATE_CHANGES:
            if name == prop and action_matches(words, actions, aliases):
                change = value
                break

        if change is not None:
            facts.append(make_fact(index, obj, prop, change, True))
        else:
            state = find_state(words, aliases, STATE_GROUPS[prop])
            if state is not None:
                facts.append(make_fact(index, obj, prop, state))
    return facts


def detect_contradictions(story):
    sentences = split_sentences(story)
    memory = {}
    facts = []
    pairs = []
    reasons = []

    for index, sentence in enumerate(sentences):
        for fact in extract_facts(sentence, index):
            facts.append(fact)
            obj = fact["object_name"]
            prop = fact["property_name"]
            value = fact["value"]
            key = (obj, prop)

            if value == "":
                memory.pop(key, None)
                continue

            if key in memory:
                previous = memory[key]
                if (previous["sentence_index"] < index
                        and previous["value"] != value and not fact["is_change"]):
                    pair = (previous["sentence_index"], index)
                    if pair not in pairs:
                        pairs.append(pair)
                    reasons.append((pair, obj, prop, previous["value"], value))

            memory[key] = fact

    return {
        "has_contradiction": len(pairs) > 0,
        "conflicting_pairs": sorted(pairs),
        "sentences": sentences,
        "facts": facts,
        "reasons": reasons
    }


def main():
    print("Story Contradiction Checker - Version 2")
    print("Enter one sentence per line. Press Enter on an empty line to finish.")
    sentences = []
    while True:
        sentence = input(f"Sentence {len(sentences) + 1}: ").strip()
        if sentence == "":
            break
        sentences.append(sentence)
    if len(sentences) < 2:
        print("Please enter at least two sentences.")
        return

    result = detect_contradictions(sentences)
    print("\nExtracted facts:")
    for fact in result["facts"]:
        value = fact["value"] or "unknown"
        print(f"S{fact['sentence_index'] + 1}: {fact['object_name']} / "
              f"{fact['property_name']} = {value}", end="")
        if fact["is_change"]:
            print(" (explicit change)")
        else:
            print()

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
