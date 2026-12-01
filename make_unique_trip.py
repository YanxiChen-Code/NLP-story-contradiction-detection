"""Make copies of the TRIP files where each story appears once.

Dataset: Storks et al. (2021), https://aclanthology.org/2021.findings-emnlp.422/

Each line of a trip-Cloze file holds a plausible story and one implausible
version of it. Several implausible versions are usually made from the same
plausible story, so that plausible story is repeated on several lines. When
stories are evaluated one at a time, the repeats count the same story more
than once. This script keeps one copy of each story.

Run (with the trip-Cloze files in the same folder):
    python3 make_unique_trip.py

It writes trip-UniqueTrain.jsonl, trip-UniqueDev.jsonl and trip-UniqueTest.jsonl.
Each line is one story:
    {"id": "20-C1", "story_id": 20, "sentences": [...],
     "has_contradiction": true, "conflict_pairs": [[1, 2]]}
Sentence indices start at 0, as in TRIP. Plausible stories have ids such as
"20-plausible" and no conflict pairs.
"""

import argparse
import json
from pathlib import Path

SPLITS = ['Train', 'Dev', 'Test']


def unique_stories(path):
    """Return the stories in a trip-Cloze file, each once, in order of first appearance."""
    stories = {}
    lines = 0
    with open(path, encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            lines += 1
            for story in row['stories']:
                sentences = story['sentences']
                has_conflict = not story['plausible']
                raw_pairs = (story.get('confl_pairs') or row.get('confl_pairs', [])) if has_conflict else []
                pairs = {tuple(sorted(pair)) for pair in raw_pairs}
                key = tuple(sentences)

                if key in stories:
                    old = stories[key]
                    if old['has_contradiction'] != has_conflict:
                        raise ValueError('The same story has two different labels: ' + old['id'])
                    # If the same story appears twice, keep every annotated conflicting pair.
                    merged = {tuple(pair) for pair in old['conflict_pairs']} | pairs
                    old['conflict_pairs'] = [list(pair) for pair in sorted(merged)]
                    continue

                if has_conflict:
                    story_name = row['example_id']
                else:
                    story_name = str(story['story_id']) + '-plausible'
                stories[key] = {'id': story_name, 'story_id': story['story_id'],
                                'sentences': sentences, 'has_contradiction': has_conflict,
                                'conflict_pairs': [list(pair) for pair in sorted(pairs)]}
    return list(stories.values()), lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', default='.', help='Folder with the trip-Cloze files')
    args = parser.parse_args()
    folder = Path(args.folder)

    for split in SPLITS:
        source = folder / ('trip-Cloze' + split + '.jsonl')
        target = folder / ('trip-Unique' + split + '.jsonl')
        if not source.is_file():
            print('Skipping', source.name, '(not found)')
            continue
        stories, lines = unique_stories(source)
        with open(target, 'w', encoding='utf-8') as file:
            for story in stories:
                file.write(json.dumps(story) + '\n')
        plausible = sum(not s['has_contradiction'] for s in stories)
        print(f'{source.name}: {lines} lines, {2 * lines} story copies -> '
              f'{target.name}: {len(stories)} stories '
              f'({plausible} plausible, {len(stories) - plausible} implausible)')


if __name__ == '__main__':
    main()
