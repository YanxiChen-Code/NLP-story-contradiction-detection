import argparse
import json
from pathlib import Path

SPLITS = ['Train', 'Dev', 'Test']


def unique_stories(path):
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
