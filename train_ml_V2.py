import argparse
import random
from pathlib import Path
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2
import Contradiction_Detector_V3 as v3
import train_ml as ml_v1
from train_ml import words, has_negation, STOP_WORDS, always_consistent, always_conflict
from evaluate_V2 import load_trip, evaluate, count_repeats

ENDINGS = ['ing', 'ed', 'es', 's']
TABLE_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def stem(word):
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) > len(ending) + 2:
            return word[:-len(ending)]
    return word


def content_words(tokens):
    result = set()
    for word in tokens:
        if word not in STOP_WORDS:
            result.add(stem(word))
    return result


def pair_features(first, second, i, j):
    first_words = words(first)
    second_words = words(second)
    first_set = content_words(first_words)
    second_set = content_words(second_words)
    shared = first_set & second_set
    all_words = first_set | second_set
    overlap = 0
    if all_words:
        overlap = len(shared) / len(all_words)

    neg1 = has_negation(first_words)
    neg2 = has_negation(second_words)
    conflict = v3.detect_contradictions([first, second])['has_contradiction']

    features = {'overlap': overlap, 'shared_count': len(shared),
                'negation_first': int(neg1), 'negation_second': int(neg2),
                'negation_mismatch': int(neg1 != neg2),
                'rule_conflict': int(conflict)}
    features['i=' + str(i)] = 1
    features['j=' + str(j)] = 1
    features['gap=' + str(j - i)] = 1
    for word in first_set:
        features['first=' + word] = 1
    for word in second_set:
        features['second=' + word] = 1
    for word in shared:
        features['shared=' + word] = 1
    return features


def make_training_data(examples):
    features = []
    labels = []
    for example in examples:
        sentences = example['sentences']
        for j in range(1, len(sentences)):
            for i in range(j):
                features.append(pair_features(sentences[i], sentences[j], i, j))
                labels.append(int((i, j) in example['pairs']))
    return features, labels


def train_model(examples):
    features, labels = make_training_data(examples)
    vectorizer = DictVectorizer()
    x_train = vectorizer.fit_transform(features)
    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    model.fit(x_train, labels)
    return model, vectorizer, labels


def best_pair(sentences, model, vectorizer):
    features = []
    pairs = []
    for j in range(1, len(sentences)):
        for i in range(j):
            features.append(pair_features(sentences[i], sentences[j], i, j))
            pairs.append((i, j))

    if not pairs:
        return None, 0

    scores = model.predict_proba(vectorizer.transform(features))[:, 1]
    best = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best]:
            best = i
    return pairs[best], scores[best]


def predict_story(sentences, model, vectorizer, threshold=0.3):
    pair, score = best_pair(sentences, model, vectorizer)
    conflicts = []
    if pair is not None and score >= threshold:
        conflicts.append(pair)
    return {'has_contradiction': bool(conflicts), 'conflicting_pairs': conflicts}


def story_group(example):
    return str(example['id']).split('-')[0]


def held_out_predictions(train, folds=5):
    groups = sorted(set(story_group(example) for example in train))
    random.seed(0)
    random.shuffle(groups)
    fold = {}
    for k in range(len(groups)):
        fold[groups[k]] = k % folds

    predictions = []
    for k in range(folds):
        training = []
        held_out = []
        for example in train:
            if fold[story_group(example)] == k:
                held_out.append(example)
            else:
                training.append(example)
        model, vectorizer, pair_labels = train_model(training)
        for example in held_out:
            pair, score = best_pair(example['sentences'], model, vectorizer)
            predictions.append((example, pair, score))
    return predictions


def story_predictions(examples, model, vectorizer):
    predictions = []
    for example in examples:
        pair, score = best_pair(example['sentences'], model, vectorizer)
        predictions.append((example, pair, score))
    return predictions


def print_thresholds(title, predictions, thresholds):
    print('\n' + title)
    print('Threshold  Accuracy  Precision  Recall      F1  Pair accuracy')
    for threshold in thresholds:
        tp = 0
        fp = 0
        tn = 0
        fn = 0
        localized = 0
        for example, pair, score in predictions:
            if score >= threshold and example['label']:
                tp += 1
                if pair in example['pairs']:
                    localized += 1
            elif score >= threshold:
                fp += 1
            elif example['label']:
                fn += 1
            else:
                tn += 1
        accuracy = (tp + tn) / len(predictions)
        precision = 0
        recall = 0
        f1 = 0
        pair_accuracy = 0
        if tp + fp:
            precision = tp / (tp + fp)
        if tp + fn:
            recall = tp / (tp + fn)
            pair_accuracy = localized / (tp + fn)
        if precision + recall:
            f1 = 2 * precision * recall / (precision + recall)
        print(f'{threshold:9.2f}{accuracy:10.3f}{precision:11.3f}{recall:8.3f}{f1:8.3f}{pair_accuracy:15.3f}')


class MLDetectorV2:
    def __init__(self, model, vectorizer, threshold):
        self.model = model
        self.vectorizer = vectorizer
        self.threshold = threshold

    def detect(self, sentences):
        return predict_story(sentences, self.model, self.vectorizer, self.threshold)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train')
    parser.add_argument('evaluation')
    parser.add_argument('--threshold', type=float, default=0.3)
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
    train_stories = set()
    for example in train:
        train_stories.add(tuple(example['sentences']))
    overlap = 0
    for example in dev:
        if tuple(example['sentences']) in train_stories:
            overlap += 1
    if overlap:
        print('Warning: exact training-story matches in evaluation:', overlap)

    v1_features, v1_labels = ml_v1.make_training_data(train)
    if len(set(v1_labels)) != 2:
        parser.error('Training data needs both conflicting and non-conflicting pairs.')
    v1_vectorizer = DictVectorizer()
    v1_model = LogisticRegression(class_weight='balanced', max_iter=1000)
    v1_model.fit(v1_vectorizer.fit_transform(v1_features), v1_labels)
    ml_v1_detector = ml_v1.MLDetector(v1_model, v1_vectorizer, 0.5)

    model, vectorizer, labels = train_model(train)
    ml_v2_detector = MLDetectorV2(model, vectorizer, args.threshold)

    print('Training stories:', len(train))
    print('Training sentence pairs:', len(labels))
    print('Conflicting pairs:', sum(labels))
    print('Other pairs:', len(labels) - sum(labels))
    print('Evaluation stories:', len(dev))
    print('ML V1 threshold:', 0.5)
    print('ML V2 threshold:', args.threshold)
    print('Repeated evaluation story instances (exact copies of an earlier story):', count_repeats(dev))

    print_thresholds('ML V2 on held-out training stories (5 folds):',
                     held_out_predictions(train), TABLE_THRESHOLDS)
    print_thresholds('ML V2 on the evaluation file:',
                     story_predictions(dev, model, vectorizer), TABLE_THRESHOLDS)

    detectors = [('All no', always_consistent), ('All yes', always_conflict),
                 ('V1', v1.detect_contradictions), ('V2', v2.detect_contradictions),
                 ('V3', v3.detect_contradictions), ('ML V1', ml_v1_detector.detect),
                 ('ML V2', ml_v2_detector.detect)]
    results = []
    for name, detector in detectors:
        metrics, counts, errors = evaluate(detector, dev)
        results.append((name, metrics, counts, errors))

    print('\nMetric             All no  All yes       V1       V2       V3    ML V1    ML V2')
    for metric in results[0][1]:
        print(f'{metric:16}', end='')
        for name, metrics, counts, errors in results:
            print(f'{metrics[metric]:9.3f}', end='')
        print()
    for name, metrics, counts, errors in results:
        print('TP, FP, TN, FN (' + name + '):', counts)

    print('\nML V2 error examples (zero-based indices):')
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
