"""Small regression checks for V3; NOT a TRIP benchmark.

One case comes from the user's reported TRIP training error (Storks et al.,
2021). The other cases, including a hot-soup control, are constructed tests.
Run: python3 test_V3.py
"""
from Contradiction_Detector_V3 import detect_contradictions

SOUP_STORY = [
    'Tom bought a new dustbin for the kitchen.',
    'Tom threw a broken plate in the dustbin.',
    'Tom got some soup from the fridge.',
    'Tom put the soup in the microwave.',
    'Tom ate the cold soup.',
]

CASES = [
    ('reported TRIP example', SOUP_STORY, [(3, 4)]),
    ('hot soup control', SOUP_STORY[:-1] + ['Tom ate the hot soup.'], []),
    ('valid movement', ['The book was on the table.', 'Anna moved the book to the shelf.', 'The book was on the shelf.'], []),
    ('unexplained movement', ['Anna left her phone at home.', 'She boarded a train.', 'She checked her phone on the train.'], [(0, 2)]),
    ('valid filling', ['The cup was empty.', 'Mary filled the cup.', 'The cup was full.'], []),
    ('unexplained filling', ['The cup was empty.', 'Mary sat down.', 'The cup was full.'], [(0, 2)]),
    ('unlisted noun with change', ['The suitcase was open.', 'Mary closed the suitcase.', 'The suitcase was closed.'], []),
    ('unlisted noun with adjective', ['The suitcase was open.', 'Mary saw the closed suitcase.'], [(0, 1)]),
    ('explicit heating', ['Bob heated the rice.', 'Bob ate the cold rice.'], [(0, 1)]),
    ('valid cooling', ['Bob heated the rice.', 'Bob cooled the rice.', 'Bob ate the cold rice.'], []),
    ('power state', ['Anna turned off the television.', 'The television was on.'], [(0, 1)]),
    ('consumed object heuristic', ['Anna ate the apple.', 'Anna ate the apple again.'], [(0, 1)]),
    ('negative statement', ['The phone was at home.', 'The phone was not on the train.'], []),
    ('unknown movement destination', ['Anna put the phone in the bag.', 'Anna moved the phone.', 'The phone was on the desk.'], []),
    ('valid wetness change', ['The blanket was dry.', 'She soaked the blanket.', 'The blanket was wet.'], []),
    ('multiple objects', ['Anna saw the broken plate and the clean towel.', 'The towel was dirty.'], [(0, 1)]),
]

if __name__ == '__main__':
    for name, story, expected in CASES:
        actual = detect_contradictions(story)['conflicting_pairs']
        assert actual == expected, f'{name}: expected {expected}, got {actual}'
        print('PASS:', name)
    print(f'All {len(CASES)} regression checks passed.')
