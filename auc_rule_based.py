from sklearn.metrics import roc_auc_score
import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2
import Contradiction_Detector_V3 as v3
from train_ml import always_consistent, always_conflict
from evaluate_V2 import load_trip


def main():
    datasets = [('Dev', load_trip('trip-UniqueDev.jsonl')),
                ('Test', load_trip('trip-UniqueTest.jsonl'))]
    systems = [('All no', always_consistent), ('All yes', always_conflict),
               ('V1', v1.detect_contradictions), ('V2', v2.detect_contradictions),
               ('V3', v3.detect_contradictions)]

    print('AUC for detecting a contradiction (0.5 is chance, 1.0 is perfect):')
    print(f"{'':24}", end='')
    for name, detector in systems:
        print(f'{name:>9}', end='')
    print()

    flagged_lines = []
    for dataset_name, examples in datasets:
        labels = [int(example['label']) for example in examples]
        print(f'{dataset_name + " (" + str(len(examples)) + ")":24}', end='')
        for name, detector in systems:
            predictions = []
            for example in examples:
                result = detector(example['sentences'])
                predictions.append(int(result['has_contradiction']))
            print(f'{roc_auc_score(labels, predictions):9.3f}', end='')
            right = 0
            wrong = 0
            for prediction, label in zip(predictions, labels):
                if prediction and label:
                    right += 1
                elif prediction:
                    wrong += 1
            flagged_lines.append(dataset_name + ' - ' + name + ': flagged ' + str(right + wrong)
                                 + ' (' + str(right) + ' right, ' + str(wrong) + ' wrong)')
        print()

    print('\nStories marked as contradictory:')
    for line in flagged_lines:
        print(line)


if __name__ == '__main__':
    main()
