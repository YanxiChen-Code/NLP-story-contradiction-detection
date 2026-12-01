# Evaluate the three versions on TRIP.
# Dataset: Storks et al. (2021), https://aclanthology.org/2021.findings-emnlp.422/
import argparse
import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2
import Contradiction_Detector_V3 as v3
from evaluate_V2 import load_trip, evaluate, count_repeats


def fact_counts(detector, examples):
    stories_with_facts = 0
    total_facts = 0
    for example in examples:
        result = detector(example['sentences'])
        facts = result['facts']
        if facts:
            stories_with_facts += 1
        total_facts += len(facts)
    return stories_with_facts, total_facts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--errors', type=int, default=5)
    args = parser.parse_args()

    examples = load_trip(args.dataset, args.limit)
    if not examples:
        print('No stories to evaluate')
        return
    print('Evaluating', len(examples), 'story instances')
    print('Repeated story instances (exact copies of an earlier story):', count_repeats(examples))

    # Use the same evaluation function as V2.
    m1, c1, e1 = evaluate(v1.detect_contradictions, examples)
    m2, c2, e2 = evaluate(v2.detect_contradictions, examples)
    m3, c3, e3 = evaluate(v3.detect_contradictions, examples)

    print('\nMetric                 V1       V2       V3')
    for name in m1:
        print(f'{name:18} {m1[name]:8.3f} {m2[name]:8.3f} {m3[name]:8.3f}')
    print('\nTP, FP, TN, FN (V1):', c1)
    print('TP, FP, TN, FN (V2):', c2)
    print('TP, FP, TN, FN (V3):', c3)

    # Run the detectors again to count how many facts were extracted.
    print('\nInformation extraction:')
    for name, detector in [('V1', v1.detect_contradictions),
                           ('V2', v2.detect_contradictions),
                           ('V3', v3.detect_contradictions)]:
        stories, facts = fact_counts(detector, examples)
        print(name, '- stories with facts:', stories, 'total facts:', facts,
              'coverage:', round(stories / len(examples), 3))

    print('\nV3 errors (zero-based sentence indices):')
    for kind in ['False positive', 'False negative', 'Localization error']:
        matching = []
        for error in e3:
            if error[0] == kind:
                matching.append(error)
        print('\n' + kind + ':', len(matching))
        for error in matching[:args.errors]:
            example = error[1]
            print('\nStory:')
            for i, sentence in enumerate(example['sentences']):
                print(i, sentence)
            print('Gold pairs:', sorted(example['pairs']))
            print('Predicted:', error[2])
            print('Extracted facts:')
            result = v3.detect_contradictions(example['sentences'])
            for fact in result['facts']:
                print(fact.sentence_index, fact.object_name, fact.property_name,
                      fact.value, fact.source)
            if not result['facts']:
                print('None')


if __name__ == '__main__':
    main()
