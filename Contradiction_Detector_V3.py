# V3: recognize more objects and states than V2.
# State tracking idea: Dalvi et al. (2018), https://aclanthology.org/N18-1144/
# Action preconditions and effects: Storks et al. (2021),
# https://aclanthology.org/2021.findings-emnlp.422/

import re

STATES = {
    'condition': ['broken', 'intact'], 'openness': ['open', 'closed'], 'wetness': ['wet', 'dry'], 'contents': ['empty', 'full'], 'cleanliness': ['clean', 'dirty'], 'temperature': ['hot', 'cold'], 'power': ['on', 'off'], 'availability': ['available', 'consumed']
}

CHANGES = [
    ('break breaks broke shatter shatters shattered', 'condition', 'broken'),
    ('repair repairs repaired fix fixes fixed', 'condition', 'intact'),
    ('open opens opened', 'openness', 'open'),
    ('close closes closed shut shuts', 'openness', 'closed'),
    ('dry dries dried', 'wetness', 'dry'),
    ('wet wets wetted soak soaks soaked', 'wetness', 'wet'),
    ('fill fills filled', 'contents', 'full'),
    ('empty empties emptied', 'contents', 'empty'),
    ('clean cleans cleaned wash washes washed', 'cleanliness', 'clean'),
    ('dirty dirties dirtied', 'cleanliness', 'dirty'),
    ('heat heats heated warm warms warmed microwave microwaves microwaved', 'temperature', 'hot'),
    ('cool cools cooled chill chills chilled freeze freezes froze frozen', 'temperature', 'cold'),
    ('turn_on turns_on turned_on switch_on switches_on switched_on', 'power', 'on'),
    ('turn_off turns_off turned_off switch_off switches_off switched_off', 'power', 'off'),
    ('eat eats ate drink drinks drank consume consumes consumed', 'availability', 'consumed'),
    ('buy buys bought get gets got receive receives received replace replaces replaced', 'availability', 'available')
]

action_changes = {}
for verbs, prop, value in CHANGES:
    for verb in verbs.split():
        action_changes[verb] = (prop, value)

MOVES = ('move moves moved carry carries carried bring brings brought take takes took '
         'put puts place places placed leave leaves left transport transports transported '
         'pick_up picks_up picked_up throw throws threw drop drops dropped remove removes removed set sets').split()
OBSERVE = 'check checks checked see sees saw find finds found use uses used read reads'.split()
NEED_AVAILABLE = 'use uses used eat eats ate drink drinks drank consume consumes consumed'.split()
HEATING_PLACES = {'microwave': 'hot', 'oven': 'hot', 'freezer': 'cold'}
DETERMINERS = 'the a an my your his her its our their this that these those some any each'.split()
LINKING = 'is are was were be been remains remained seems seemed looks looked'.split()
LOCATION_WORDS = 'in inside at on onto into to under behind near from'.split()
STOP_WORDS = ('by with for of out over after before through around next between '
              'i you he she it we they me him them us who which what there '
              'and or but then so as when while because although still very really now later '
              'again all already just only more most much too up down back not no').split()
OTHER_VERBS = ('sat sit sits stood stand stands went go goes came come comes said say says '
               'ran run runs fell fall falls made make makes had has have did do does walked walk walks '
               'started starts stopped stops arrived arrives cut cuts grabbed grabs held holds '
               'wrote writes slept sleeps lay lies liked likes wanted').split()
UNCERTAIN_WORDS = 'not never if might could would will should wanted planned'.split()
QUANTITIES = 'one two three four five six seven eight nine ten many several few'.split()
ALIASES = {'cell phone': 'phone', 'cellphone': 'phone', 'telephone': 'phone',
           'keys': 'key', 'shoes': 'shoe', 'glasses': 'glasses',
           'water bottle': 'bottle', 'refrigerator': 'fridge'}

class Fact:
    def __init__(self, index, obj, prop, value, is_change=False, source='observation'):
        self.sentence_index = index
        self.object_name = obj
        self.property_name = prop
        self.value = value
        self.is_change = is_change
        self.source = source


def split_sentences(story):
    if isinstance(story, str):
        sentences = re.findall(r'[^.!?\n]+[.!?]*', story.strip())
        return [s.strip() for s in sentences if s.strip()]
    return list(story)


def state_property(word):
    for prop in STATES:
        if word in STATES[prop]:
            return prop
    return None


def tokenize(sentence):
    words = re.findall(r"[a-z]+|[0-9]+|[.,!?;:]", sentence.lower())
    result = []
    i = 0
    while i < len(words):
        if i + 1 < len(words):
            phrase = words[i] + '_' + words[i+1]
            if phrase in action_changes or phrase in MOVES:
                result.append(phrase)
                i += 2
                continue
        result.append(words[i])
        i += 1
    return result


def normalize_noun(words):
    phrase = ' '.join(words)
    if phrase in ALIASES:
        return ALIASES[phrase]
    if phrase == 'living room':
        return phrase
    noun = words[-1]
    if noun in ALIASES:
        return ALIASES[noun]
    if len(noun) > 4 and noun.endswith('ies'):
        noun = noun[:-3] + 'y'
    elif len(noun) > 3 and noun.endswith('s') and not noun.endswith(('ss', 'us', 'is')):
        noun = noun[:-1]
    return noun


def read_noun(words, start):
    i = start
    if i < len(words) and words[i] in DETERMINERS:
        i += 1
    nouns = []
    adjectives = []
    while i < len(words) and i - start < 5:
        word = words[i]
        prop = state_property(word)
        if prop and word not in ['on', 'off'] and not nouns:
            adjectives.append(word)
        elif word in DETERMINERS or word in LINKING or word in LOCATION_WORDS or word in STOP_WORDS:
            break
        elif word in action_changes or word in MOVES or word in OBSERVE or word in OTHER_VERBS:
            if word == 'microwave' and not nouns:
                nouns.append(word)
            else:
                break
        elif word.isdigit() or word in QUANTITIES:
            pass
        elif not word.isalpha():
            break
        else:
            nouns.append(word)
        i += 1
    if not nouns:
        return None, i, []
    return normalize_noun(nouns), i, adjectives


def read_location(words, start):
    if start >= len(words) or words[start] not in LOCATION_WORDS:
        return None
    if words[start] == 'from':
        return None
    place, end, adjectives = read_noun(words, start + 1)
    return place


def add_fact(facts, index, obj, prop, value, change=False, source='observation'):
    for fact in facts:
        if fact.object_name == obj and fact.property_name == prop and fact.value == value and fact.source == source:
            return
    facts.append(Fact(index, obj, prop, value, change, source))


def extract_facts(sentence, index):
    text = sentence.lower().replace('’', "'")
    words = tokenize(text)
    for word in words:
        if word in UNCERTAIN_WORDS:
            return []
    if "n't" in text or text.strip().endswith('?'):
        return []

    observations = []
    requirements = []
    effects = []

    for i in range(len(words)):
        if i != 0 and words[i] not in DETERMINERS:
            continue
        obj, end, adjectives = read_noun(words, i)
        if obj is None:
            continue
        for adjective in adjectives:
            add_fact(observations, index, obj, state_property(adjective), adjective)
        if end < len(words) and words[end] in LINKING:
            pos = end + 1
            while pos < len(words) and words[pos] in ['still', 'very', 'really']:
                pos += 1
            if pos == len(words):
                continue
            place = read_location(words, pos)
            prop = state_property(words[pos])
            if place:
                add_fact(observations, index, obj, 'location', place)
            elif prop:
                add_fact(observations, index, obj, prop, words[pos])

    for i in range(len(words)):
        verb = words[i]
        if verb not in action_changes and verb not in MOVES and verb not in OBSERVE:
            continue
        if i > 0 and words[i-1] in DETERMINERS:
            continue
        obj, end, adjectives = read_noun(words, i+1)
        if obj is None:
            continue
        for adjective in adjectives:
            add_fact(observations, index, obj, state_property(adjective), adjective)
        if verb in NEED_AVAILABLE:
            add_fact(requirements, index, obj, 'availability', 'available', False, 'requirement')
        if verb in action_changes:
            prop, value = action_changes[verb]
            add_fact(effects, index, obj, prop, value, True, 'action')
        place = read_location(words, end)
        if verb in MOVES:
            add_fact(effects, index, obj, 'location', place or '', True, 'action')
            if place in HEATING_PLACES and words[end] in ['in', 'inside', 'into']:
                add_fact(effects, index, obj, 'temperature', HEATING_PLACES[place], True, 'expected effect')
        elif verb in OBSERVE and place:
            add_fact(observations, index, obj, 'location', place)

    return observations + requirements + effects


def detect_contradictions(story):
    sentences = split_sentences(story)
    memory = {}
    facts = []
    pairs = set()
    reasons = []
    for index, sentence in enumerate(sentences):
        for fact in extract_facts(sentence, index):
            facts.append(fact)
            key = (fact.object_name, fact.property_name)
            if not fact.value:
                memory.pop(key, None)
                continue
            if key in memory:
                old = memory[key]
                if old.sentence_index < index and old.value != fact.value and not fact.is_change:
                    pair = (old.sentence_index, index)
                    pairs.add(pair)
                    reasons.append((pair, old, fact))
            memory[key] = fact
    return {'has_contradiction': bool(pairs), 'conflicting_pairs': sorted(pairs),
            'sentences': sentences, 'facts': facts, 'reasons': reasons}


def main():
    print('Version 3 - enter one sentence per line, then an empty line')
    sentences = []
    while True:
        sentence = input('Sentence: ').strip()
        if not sentence:
            break
        sentences.append(sentence)
    result = detect_contradictions(sentences)
    print('\nExtracted facts:')
    for fact in result['facts']:
        print(fact.sentence_index + 1, fact.object_name, fact.property_name, fact.value, fact.source)
    if result['has_contradiction']:
        print('\nPotential contradiction detected')
        for pair, old, new in result['reasons']:
            print(sentences[pair[0]])
            print(sentences[pair[1]])
            print(new.object_name, new.property_name, old.value, '->', new.value)
    else:
        print('No contradiction detected')


if __name__ == '__main__':
    main()
