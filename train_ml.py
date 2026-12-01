# Train a simple sentence-pair classifier on TRIP.
# Dataset: Storks et al. (2021), https://aclanthology.org/2021.findings-emnlp.422/
# Logistic regression and DictVectorizer are from scikit-learn.
# The feature extraction and story prediction rules are written for this project.

import argparse
import re
from pathlib import Path
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2
import Contradiction_Detector_V3 as v3
from evaluate_V2 import load_trip, evaluate, count_repeats

NEGATION = ['no', 'not', 'never', 'nothing', 'nobody', 'nowhere', 'neither', 'nor', 'without']
STOP_WORDS = ['a', 'an', 'the', 'to', 'of', 'in', 'on', 'at', 'and', 'is', 'was',
              'were', 'be', 'it', 'he', 'she', 'they', 'his', 'her', 'their']


def words(sentence):
    sentence = sentence.lower().replace('’', "'")
    # Turn didn't, wasn't, etc. into a word followed by 'not'.
    sentence = sentence.replace("n't", ' not')
    return re.findall('[a-z]+', sentence)


def has_negation(tokens):
    for word in tokens:
        if word in NEGATION:
            return True
    return False


def pair_features(first, second):
    first_words = words(first)
    second_words = words(second)
    first_set = set(first_words) - set(STOP_WORDS)
    second_set = set(second_words) - set(STOP_WORDS)
    shared = first_set & second_set
    all_words = first_set | second_set
    overlap = 0
    if all_words:
        overlap = len(shared) / len(all_words)

    neg1 = has_negation(first_words)
    neg2 = has_negation(second_words)
    # Only give V3 these two sentences, not the rest of the story.
    # A conflicting fact is a possible incompatible value for the same object and property, as identified by the existing rules in V3.
    conflict = v3.detect_contradictions([first, second])['has_contradiction']

    features = {'overlap': overlap, 'shared_count': len(shared),
                'negation_first': int(neg1), 'negation_second': int(neg2),
                'negation_mismatch': int(neg1 != neg2),
                'rule_conflict': int(conflict)}
    # Simple binary word features also let the classifier learn lexical cues.
    for word in first_set:
        features['first=' + word] = 1
    for word in second_set:
        features['second=' + word] = 1
    return features


def make_training_data(examples):
    features = []
    labels = []
    for example in examples:
        sentences = example['sentences']
        for j in range(1, len(sentences)):
            for i in range(j):
                features.append(pair_features(sentences[i], sentences[j]))
                # An annotated pair is positive. Other pairs are treated as negative.
                labels.append(int((i, j) in example['pairs']))
    return features, labels


def predict_story(sentences, model, vectorizer, threshold=0.5):
    features = []
    pairs = []
    for j in range(1, len(sentences)):
        for i in range(j):
            features.append(pair_features(sentences[i], sentences[j]))
            pairs.append((i, j))

    if not pairs:
        return {'has_contradiction': False, 'conflicting_pairs': []}

    # column 1 is the conflict score.
    scores = model.predict_proba(vectorizer.transform(features))[:, 1]
    best = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best]:
            best = i
    conflicts = []
    if scores[best] >= threshold:
        conflicts.append(pairs[best])
    return {'has_contradiction': bool(conflicts), 'conflicting_pairs': conflicts}


class MLDetector:
    def __init__(self, model, vectorizer, threshold):
        self.model = model
        self.vectorizer = vectorizer
        self.threshold = threshold

    def detect(self, sentences):
        return predict_story(sentences, self.model, self.vectorizer, self.threshold)


def always_consistent(sentences):
    return {'has_contradiction': False, 'conflicting_pairs': []}


def always_conflict(sentences):
    # For localization this baseline always guesses the first two sentences.
    pairs = []
    if len(sentences) >= 2:
        pairs.append((0, 1))
    return {'has_contradiction': bool(pairs), 'conflicting_pairs': pairs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train')
    parser.add_argument('evaluation')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--errors', type=int, default=3)
    args = parser.parse_args()
    if Path(args.train).resolve() == Path(args.evaluation).resolve():
        parser.error('Use separate training and evaluation files.')
    if not 0 <= args.threshold <= 1 or args.errors < 0:
        parser.error('Threshold must be between 0 and 1 and errors cannot be negative.')

    train = load_trip(args.train)
    dev = load_trip(args.evaluation)
    if not train or not dev:
        parser.error('Both datasets must contain stories.')
    # Check for identical full stories crossing the two splits.
    train_stories = set()
    for example in train:
        train_stories.add(tuple(example['sentences']))
    overlap = 0
    for example in dev:
        if tuple(example['sentences']) in train_stories:
            overlap += 1
    if overlap:
        print('Warning: exact training-story matches in evaluation:', overlap)

    features, labels = make_training_data(train)
    if len(set(labels)) != 2:
        parser.error('Training data needs both conflicting and non-conflicting pairs.')
    vectorizer = DictVectorizer()
    x_train = vectorizer.fit_transform(features)
    # Positive pairs are rare, so give them extra weight during training.
    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    model.fit(x_train, labels)
    print('Training stories:', len(train))
    print('Training sentence pairs:', len(labels))
    print('Conflicting pairs:', sum(labels))
    print('Other pairs:', len(labels) - sum(labels))
    print('Evaluation stories:', len(dev))
    print('Threshold:', args.threshold)
    print('Repeated evaluation story instances (exact copies of an earlier story):', count_repeats(dev))

    ml_detector = MLDetector(model, vectorizer, args.threshold)

    detectors = [('All no', always_consistent), ('All yes', always_conflict),
                 ('V1', v1.detect_contradictions), ('V2', v2.detect_contradictions),
                 ('V3', v3.detect_contradictions), ('ML', ml_detector.detect)]
    results = []
    for name, detector in detectors:
        metrics, counts, errors = evaluate(detector, dev)
        results.append((name, metrics, counts, errors))

    print('\nMetric             All no  All yes       V1       V2       V3       ML')
    for metric in results[0][1]:
        print(f'{metric:16}', end='')
        for name, metrics, counts, errors in results:
            print(f'{metrics[metric]:9.3f}', end='')
        print()
    for name, metrics, counts, errors in results:
        print('TP, FP, TN, FN (' + name + '):', counts)

    print('\nML error examples (zero-based indices):')
    for kind in ['False positive', 'False negative', 'Localization error']:
        matching = []
        for error in results[-1][3]:
            if error[0] == kind:
                matching.append(error)
        print('\n' + kind + ':', len(matching))
        for error in matching[:args.errors]:
            example = error[1]
            for i, sentence in enumerate(example['sentences']):
                print(i, sentence)
            print('Gold:', sorted(example['pairs']), 'Predicted:', error[2])
            print()


if __name__ == '__main__':
    main()
