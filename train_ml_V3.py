import argparse
import random
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2
import Contradiction_Detector_V3 as v3
import train_ml as ml_v1
import train_ml_V2 as ml_v2
from train_ml import always_consistent, always_conflict
from evaluate_V2 import load_trip, evaluate, count_repeats

MODEL_NAME = 'all-MiniLM-L6-v2'
TABLE_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def add_embeddings(sentences, encoder, embeddings):
    missing = []
    for sentence in sentences:
        if sentence not in embeddings and sentence not in missing:
            missing.append(sentence)
    if missing:
        vectors = encoder.encode(missing, normalize_embeddings=True)
        for sentence, vector in zip(missing, vectors):
            embeddings[sentence] = vector


def embed_examples(examples, encoder, embeddings):
    sentences = set()
    for example in examples:
        for sentence in example['sentences']:
            sentences.add(sentence)
    add_embeddings(sorted(sentences), encoder, embeddings)


def embedding_features(first, second, embeddings):
    a = embeddings[first]
    b = embeddings[second]
    similarity = float(np.dot(a, b))
    return np.concatenate([a, b, np.abs(a - b), [similarity]])


def pair_data(sentences, embeddings):
    word_features = []
    dense_features = []
    pairs = []
    for j in range(1, len(sentences)):
        for i in range(j):
            word_features.append(ml_v2.pair_features(sentences[i], sentences[j], i, j))
            dense_features.append(embedding_features(sentences[i], sentences[j], embeddings))
            pairs.append((i, j))
    return word_features, dense_features, pairs


def build_matrix(word_features, dense_features, vectorizer, weight):
    word_part = vectorizer.transform(word_features)
    dense_part = csr_matrix(np.array(dense_features) * weight)
    return hstack([word_part, dense_part]).tocsr()


def train_model(examples, embeddings, weight):
    word_features = []
    dense_features = []
    labels = []
    for example in examples:
        words, dense, pairs = pair_data(example['sentences'], embeddings)
        word_features += words
        dense_features += dense
        for pair in pairs:
            labels.append(int(pair in example['pairs']))
    vectorizer = DictVectorizer()
    vectorizer.fit(word_features)
    x_train = build_matrix(word_features, dense_features, vectorizer, weight)
    model = LogisticRegression(class_weight='balanced', max_iter=2000)
    model.fit(x_train, labels)
    return model, vectorizer, labels


def best_pair(sentences, model, vectorizer, weight, embeddings):
    word_features, dense_features, pairs = pair_data(sentences, embeddings)
    if not pairs:
        return None, 0
    x = build_matrix(word_features, dense_features, vectorizer, weight)
    scores = model.predict_proba(x)[:, 1]
    best = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best]:
            best = i
    return pairs[best], scores[best]


def held_out_predictions(train, embeddings, weight, folds=5):
    groups = sorted(set(ml_v2.story_group(example) for example in train))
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
            if fold[ml_v2.story_group(example)] == k:
                held_out.append(example)
            else:
                training.append(example)
        model, vectorizer, labels = train_model(training, embeddings, weight)
        for example in held_out:
            pair, score = best_pair(example['sentences'], model, vectorizer, weight, embeddings)
            predictions.append((example, pair, score))
    return predictions


def story_predictions(examples, model, vectorizer, weight, embeddings):
    predictions = []
    for example in examples:
        pair, score = best_pair(example['sentences'], model, vectorizer, weight, embeddings)
        predictions.append((example, pair, score))
    return predictions


class MLDetectorV3:
    def __init__(self, model, vectorizer, weight, encoder, embeddings, threshold):
        self.model = model
        self.vectorizer = vectorizer
        self.weight = weight
        self.encoder = encoder
        self.embeddings = embeddings
        self.threshold = threshold

    def detect(self, sentences):
        add_embeddings(sentences, self.encoder, self.embeddings)
        pair, score = best_pair(sentences, self.model, self.vectorizer, self.weight, self.embeddings)
        conflicts = []
        if pair is not None and score >= self.threshold:
            conflicts.append(pair)
        return {'has_contradiction': bool(conflicts), 'conflicting_pairs': conflicts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train')
    parser.add_argument('evaluation')
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--weight', type=float, default=1.0)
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

    v2_model, v2_vectorizer, v2_labels = ml_v2.train_model(train)
    ml_v2_detector = ml_v2.MLDetectorV2(v2_model, v2_vectorizer, 0.3)

    print('Loading sentence embedding model:', MODEL_NAME)
    encoder = SentenceTransformer(MODEL_NAME)
    embeddings = {}
    embed_examples(train, encoder, embeddings)
    embed_examples(dev, encoder, embeddings)
    print('Sentences embedded:', len(embeddings))

    model, vectorizer, labels = train_model(train, embeddings, args.weight)
    ml_v3_detector = MLDetectorV3(model, vectorizer, args.weight, encoder, embeddings, args.threshold)

    print('Training stories:', len(train))
    print('Training sentence pairs:', len(labels))
    print('Conflicting pairs:', sum(labels))
    print('Other pairs:', len(labels) - sum(labels))
    print('Evaluation stories:', len(dev))
    print('ML V1 threshold:', 0.5)
    print('ML V2 threshold:', 0.3)
    print('ML V3 threshold:', args.threshold)
    print('ML V3 embedding weight:', args.weight)
    print('Repeated evaluation story instances (exact copies of an earlier story):', count_repeats(dev))

    ml_v2.print_thresholds('ML V3 on held-out training stories (5 folds):',
                           held_out_predictions(train, embeddings, args.weight), TABLE_THRESHOLDS)
    ml_v2.print_thresholds('ML V3 on the evaluation file:',
                           story_predictions(dev, model, vectorizer, args.weight, embeddings), TABLE_THRESHOLDS)

    detectors = [('All no', always_consistent), ('All yes', always_conflict),
                 ('V1', v1.detect_contradictions), ('V2', v2.detect_contradictions),
                 ('V3', v3.detect_contradictions), ('ML V1', ml_v1_detector.detect),
                 ('ML V2', ml_v2_detector.detect), ('ML V3', ml_v3_detector.detect)]
    results = []
    for name, detector in detectors:
        metrics, counts, errors = evaluate(detector, dev)
        results.append((name, metrics, counts, errors))

    print('\nMetric             All no  All yes       V1       V2       V3    ML V1    ML V2    ML V3')
    for metric in results[0][1]:
        print(f'{metric:16}', end='')
        for name, metrics, counts, errors in results:
            print(f'{metrics[metric]:9.3f}', end='')
        print()
    for name, metrics, counts, errors in results:
        print('TP, FP, TN, FN (' + name + '):', counts)

    print('\nML V3 error examples (zero-based indices):')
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
