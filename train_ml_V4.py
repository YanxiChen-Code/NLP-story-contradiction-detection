import argparse
import random
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import Contradiction_Detector_V1 as v1
import Contradiction_Detector_V2 as v2
import Contradiction_Detector_V3 as v3
import train_ml as ml_v1
import train_ml_V2 as ml_v2
import train_ml_V3 as ml_v3
from train_ml import always_consistent, always_conflict
from evaluate_V2 import load_trip, evaluate, count_repeats

MODEL_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
TABLE_THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99]
MAX_LENGTH = 256


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def pair_text(sentences, i, j):
    story = ' '.join(sentences)
    pair = sentences[i] + ' ' + sentences[j]
    return story, pair


def make_pairs(examples):
    stories = []
    pairs = []
    labels = []
    for example in examples:
        sentences = example['sentences']
        for j in range(1, len(sentences)):
            for i in range(j):
                story, pair = pair_text(sentences, i, j)
                stories.append(story)
                pairs.append(pair)
                labels.append(float((i, j) in example['pairs']))
    return stories, pairs, labels


def encode(tokenizer, stories, pairs, device):
    batch = tokenizer(stories, pairs, padding=True, truncation=True,
                      max_length=MAX_LENGTH, return_tensors='pt')
    return {name: value.to(device) for name, value in batch.items()}


def train_model(examples, model_name, epochs, batch_size, learning_rate, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
    model.to(device)

    stories, pairs, labels = make_pairs(examples)
    positives = sum(labels)
    negatives = len(labels) - positives
    weight = torch.tensor([negatives / positives], device=device)
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    order = list(range(len(labels)))
    for epoch in range(epochs):
        model.train()
        random.shuffle(order)
        total_loss = 0
        steps = 0
        for start in range(0, len(order), batch_size):
            chosen = order[start:start + batch_size]
            batch = encode(tokenizer, [stories[k] for k in chosen],
                           [pairs[k] for k in chosen], device)
            target = torch.tensor([labels[k] for k in chosen], device=device)
            logits = model(**batch).logits.squeeze(-1)
            loss = loss_function(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        print('Epoch', epoch + 1, 'of', epochs, '- average loss:', round(total_loss / steps, 4))
    return model, tokenizer, labels


def best_pair(sentences, model, tokenizer, device):
    stories = []
    texts = []
    pairs = []
    for j in range(1, len(sentences)):
        for i in range(j):
            story, pair = pair_text(sentences, i, j)
            stories.append(story)
            texts.append(pair)
            pairs.append((i, j))
    if not pairs:
        return None, 0

    model.eval()
    with torch.no_grad():
        batch = encode(tokenizer, stories, texts, device)
        scores = torch.sigmoid(model(**batch).logits.squeeze(-1)).tolist()
    best = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best]:
            best = i
    return pairs[best], scores[best]


def story_predictions(examples, model, tokenizer, device):
    predictions = []
    for example in examples:
        pair, score = best_pair(example['sentences'], model, tokenizer, device)
        predictions.append((example, pair, score))
    return predictions


def split_training(train, parts=10):
    groups = sorted(set(ml_v2.story_group(example) for example in train))
    random.shuffle(groups)
    held_out_groups = set(groups[:len(groups) // parts])
    training = []
    held_out = []
    for example in train:
        if ml_v2.story_group(example) in held_out_groups:
            held_out.append(example)
        else:
            training.append(example)
    return training, held_out


def train_v1(examples):
    features, labels = ml_v1.make_training_data(examples)
    vectorizer = DictVectorizer()
    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    model.fit(vectorizer.fit_transform(features), labels)
    return model, vectorizer, labels


def v1_top_score(sentences, model, vectorizer):
    features = []
    for j in range(1, len(sentences)):
        for i in range(j):
            features.append(ml_v1.pair_features(sentences[i], sentences[j]))
    if not features:
        return 0
    return max(model.predict_proba(vectorizer.transform(features))[:, 1])


def auc(examples, scores):
    labels = [int(example['label']) for example in examples]
    return roc_auc_score(labels, scores)


def earlier_version_aucs(training, examples, embeddings):
    model, vectorizer, labels = train_v1(training)
    v1_scores = [v1_top_score(example['sentences'], model, vectorizer) for example in examples]
    model, vectorizer, labels = ml_v2.train_model(training)
    v2_scores = [ml_v2.best_pair(example['sentences'], model, vectorizer)[1] for example in examples]
    model, vectorizer, labels = ml_v3.train_model(training, embeddings, 1.0)
    v3_scores = [ml_v3.best_pair(example['sentences'], model, vectorizer, 1.0, embeddings)[1]
                 for example in examples]
    return [auc(examples, v1_scores), auc(examples, v2_scores), auc(examples, v3_scores)]


class MLDetectorV4:
    def __init__(self, predictions, model, tokenizer, device, threshold):
        self.saved = {}
        for example, pair, score in predictions:
            self.saved[tuple(example['sentences'])] = (pair, score)
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.threshold = threshold

    def detect(self, sentences):
        key = tuple(sentences)
        if key not in self.saved:
            self.saved[key] = best_pair(sentences, self.model, self.tokenizer, self.device)
        pair, score = self.saved[key]
        conflicts = []
        if pair is not None and score >= self.threshold:
            conflicts.append(pair)
        return {'has_contradiction': bool(conflicts), 'conflicting_pairs': conflicts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('train')
    parser.add_argument('evaluation')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--model', default=MODEL_NAME)
    parser.add_argument('--errors', type=int, default=3)
    args = parser.parse_args()
    if Path(args.train).resolve() == Path(args.evaluation).resolve():
        parser.error('Use separate training and evaluation files.')
    if not 0 <= args.threshold <= 1 or args.errors < 0:
        parser.error('Threshold must be between 0 and 1 and errors cannot be negative.')

    random.seed(0)
    torch.manual_seed(0)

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

    v1_model, v1_vectorizer, v1_labels = train_v1(train)
    if len(set(v1_labels)) != 2:
        parser.error('Training data needs both conflicting and non-conflicting pairs.')
    ml_v1_detector = ml_v1.MLDetector(v1_model, v1_vectorizer, 0.5)

    v2_model, v2_vectorizer, v2_labels = ml_v2.train_model(train)
    ml_v2_detector = ml_v2.MLDetectorV2(v2_model, v2_vectorizer, 0.3)

    encoder = SentenceTransformer(ml_v3.MODEL_NAME)
    embeddings = {}
    ml_v3.embed_examples(train, encoder, embeddings)
    ml_v3.embed_examples(dev, encoder, embeddings)
    v3_model, v3_vectorizer, v3_labels = ml_v3.train_model(train, embeddings, 1.0)
    ml_v3_detector = ml_v3.MLDetectorV3(v3_model, v3_vectorizer, 1.0, encoder, embeddings, 0.3)

    device = get_device()
    training, held_out = split_training(train)
    print('ML V4 model:', args.model)
    print('Device:', device)
    print('ML V4 training stories:', len(training))
    print('ML V4 held-out training stories:', len(held_out))
    model, tokenizer, labels = train_model(training, args.model, args.epochs,
                                           args.batch_size, args.learning_rate, device)
    print('ML V4 training sentence pairs:', len(labels))
    print('Conflicting pairs:', int(sum(labels)))
    print('Other pairs:', int(len(labels) - sum(labels)))
    print('Evaluation stories:', len(dev))
    print('ML V1 threshold:', 0.5)
    print('ML V2 threshold:', 0.3)
    print('ML V3 threshold:', 0.3)
    print('ML V4 threshold:', args.threshold)
    print('Repeated evaluation story instances (exact copies of an earlier story):', count_repeats(dev))

    held_out_results = story_predictions(held_out, model, tokenizer, device)
    dev_results = story_predictions(dev, model, tokenizer, device)
    ml_v2.print_thresholds('ML V4 on held-out training stories:', held_out_results, TABLE_THRESHOLDS)
    ml_v2.print_thresholds('ML V4 on the evaluation file:', dev_results, TABLE_THRESHOLDS)
    ml_v4_detector = MLDetectorV4(dev_results, model, tokenizer, device, args.threshold)

    held_out_aucs = earlier_version_aucs(training, held_out, embeddings)
    held_out_aucs.append(auc(held_out, [score for example, pair, score in held_out_results]))
    dev_aucs = earlier_version_aucs(train, dev, embeddings)
    dev_aucs.append(auc(dev, [score for example, pair, score in dev_results]))
    print('\nAUC for detecting a contradiction (0.5 is chance, 1.0 is perfect):')
    print('                              ML V1    ML V2    ML V3    ML V4')
    print('Held-out training stories', end='')
    for value in held_out_aucs:
        print(f'{value:9.3f}', end='')
    print()
    print('Evaluation file          ', end='')
    for value in dev_aucs:
        print(f'{value:9.3f}', end='')
    print()

    detectors = [('All no', always_consistent), ('All yes', always_conflict),
                 ('V1', v1.detect_contradictions), ('V2', v2.detect_contradictions),
                 ('V3', v3.detect_contradictions), ('ML V1', ml_v1_detector.detect),
                 ('ML V2', ml_v2_detector.detect), ('ML V3', ml_v3_detector.detect),
                 ('ML V4', ml_v4_detector.detect)]
    results = []
    for name, detector in detectors:
        metrics, counts, errors = evaluate(detector, dev)
        results.append((name, metrics, counts, errors))

    print('\nMetric             All no  All yes       V1       V2       V3    ML V1    ML V2    ML V3    ML V4')
    for metric in results[0][1]:
        print(f'{metric:16}', end='')
        for name, metrics, counts, errors in results:
            print(f'{metrics[metric]:9.3f}', end='')
        print()
    for name, metrics, counts, errors in results:
        print('TP, FP, TN, FN (' + name + '):', counts)

    print('\nML V4 error examples (zero-based indices):')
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
