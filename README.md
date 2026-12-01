# Contradiction Detection in Short Stories

## Project Overview

This is our NLP final project. Our goal is to determine whether a short story contains a contradiction and identify the two sentences that conflict with each other.

**Research question:** Can a model be trained to detect events in a short story that contradict what has already been established and identify where the contradiction occurs?

We started with rule-based methods and then moved to machine learning because our rules could not detect most contradictions in the dataset.

## Dataset

We use the TRIP dataset (Storks et al., 2021). It contains pairs of plausible and implausible stories, with annotations for the conflicting sentences. We treat implausible stories as contradictory and plausible stories as consistent.

- `trip-ClozeTrain.jsonl`: training and rule development.
- `trip-ClozeDev.jsonl`: development and evaluation during the project.
- `trip-ClozeTest.jsonl`: final evaluation. We have not used it yet.

Repeated stories within a split are counted separately in our experiments.

Dataset: https://huggingface.co/datasets/sled-umich/TRIP

### Counting each story once

Each line of a trip-Cloze file holds a plausible story and one implausible version of it. Several implausible versions are usually made from the same plausible story, so that plausible story appears on several lines. When we evaluate one story at a time, it is counted once for every line it appears on.

`make_unique_trip.py` writes a copy of each split that lists every story once (`trip-UniqueTrain.jsonl`, `trip-UniqueDev.jsonl`, `trip-UniqueTest.jsonl`). All the scripts accept both formats.

| Split | Lines in trip-Cloze file | Story instances | Unique stories (plausible + implausible) |
| --- | ---: | ---: | ---: |
| Train | 799 | 1,598 | 1,168 (370 + 798) |
| Dev | 322 | 644 | 474 (152 + 322) |
| Test | 351 | 702 | 504 (153 + 351) |

One implausible story appears twice in the training file; the unique file keeps it once.

On the unique development file, always predicting a contradiction scores 0.679 accuracy (322 of 474), compared with 0.500 when repeats are counted. The first results table below uses the trip-Cloze files. The tables after it use the unique files.

## Development Progress

### V1 - Basic contradiction detection

We used a small list of objects and locations to check whether the same object appeared in different places. The program could identify conflicting sentences, but it did not keep track of changes throughout the story.

For example, if a book is on a table, someone moves it to a shelf, and it is later on the shelf, V1 may still report a contradiction.

### V2 - Entity state tracking

We added a dictionary to remember the most recent location and physical state of each object. Actions such as moving an object or opening a door can update its state. We also added states such as empty/full and broken/intact.

This helped the program handle some normal changes in our small examples. However, when we tested the first 30 TRIP training pairs (60 story instances), both V1 and V2 had 50% accuracy and zero recall. Neither version detected a contradiction.

### V3 - Improved information extraction

We found that the program often failed to recognize objects and their states in TRIP. V3 uses simple word and noun phrase patterns to recognize more objects without listing every object in advance. It also recognizes phrases such as "cold soup" and adds some basic action-effect rules.

V3 detected more contradictions in one preliminary experiment. On the full development split, all three rule-based versions failed to detect any contradictions.

These results showed that our rules were too limited for the variety of stories in TRIP. They also showed that state tracking depends on being able to extract the relevant information first.

### Machine learning V1

We switched to logistic regression using scikit-learn. Instead of making predictions based only on fixed rules, we let the model learn from labeled sentence pairs in the TRIP training set.

We use four main types of features:

- Word overlap: how many words the two sentences share and their overlap ratio, after removing common words.
- Negation: whether either sentence contains words such as no, not, never, nobody, nothing, neither or without, including contractions such as didn't. We also check whether only one sentence contains negation.
- Conflicting facts: whether V3 finds a possible conflict about the same object's location or physical state in the two sentences.
- Word features: which words appear in the first and second sentences.

For training, an annotated conflicting pair receives label 1. Other pairs receive label 0. We give the conflicting class extra weight because it is much smaller than the other class.

For each story, the model scores all sentence pairs and selects the pair with the highest conflict score. If the score is at least 0.5, the story is marked as contradictory. The current ML system only compares two sentences at a time; it does not use full-story state tracking.

### Machine learning V2

ML V2 (`train_ml_V2.py`) is the same logistic regression model as ML V1 with three more kinds of features and a lower threshold.

- Sentence positions: which two sentences are being compared and how far apart they are. Most annotated conflicts are near the end of a story, and ML V1 could not use that.
- Word endings: we remove `-ing`, `-ed`, `-es` and `-s` so that words such as "breaks" and "breaking" count as the same word. This is a simple rule, so it does not handle irregular forms such as "broke".
- Shared words: ML V1 only knew how many words two sentences share. ML V2 also has a feature for each shared word, such as `shared=glass`.

We also changed the threshold from 0.5 to 0.3. To choose it, we split the training stories into five parts, trained on four parts and scored the fifth, and compared several thresholds on those held-out stories. The development set was not used to choose it.

### Machine learning V3

ML V3 (`train_ml_V3.py`) keeps all the ML V2 features and adds sentence embeddings. We use the pretrained `all-MiniLM-L6-v2` model from the sentence-transformers library, which turns each sentence into 384 numbers. Sentences with similar meanings get similar numbers, even when they use different words.

For each pair of sentences we add the embedding of the first sentence, the embedding of the second sentence, the absolute difference between them, and their similarity score. The classifier is still logistic regression and the threshold is still 0.3.

## Development Set Results

The ML model was trained on 1,598 story instances, producing 16,404 sentence pairs (930 conflicting and 15,474 other pairs). We evaluated all systems on 644 development story instances, including 322 plausible and 322 implausible instances.

| Metric | All no | All yes | V1 | V2 | V3 | ML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.578 |
| Precision | 0.000 | 0.500 | 0.000 | 0.000 | 0.000 | 0.550 |
| Recall | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.857 |
| F1 | 0.000 | 0.667 | 0.000 | 0.000 | 0.000 | 0.670 |
| Pair accuracy | 0.000 | 0.118 | 0.000 | 0.000 | 0.000 | 0.447 |

All no always predicts consistent. 
All yes always predicts contradictory and guesses the first two sentences for localization. 
Pair accuracy counts exact matches to any annotated conflicting pair out of all implausible story instances, including missed contradictions.

The ML results above use a threshold of 0.5.

### Results with each story counted once

These results use `trip-UniqueTrain.jsonl` (1,168 stories) for training and `trip-UniqueDev.jsonl` for evaluation (474 stories: 152 plausible and 322 implausible). ML V1 uses a threshold of 0.5. ML V2 and ML V3 use 0.3.

| Metric | All no | All yes | V1 | V2 | V3 | ML V1 | ML V2 | ML V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.321 | 0.679 | 0.321 | 0.321 | 0.321 | 0.688 | 0.694 | 0.696 |
| Precision | 0.000 | 0.679 | 0.000 | 0.000 | 0.000 | 0.731 | 0.704 | 0.714 |
| Recall | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.854 | 0.947 | 0.922 |
| F1 | 0.000 | 0.809 | 0.000 | 0.000 | 0.000 | 0.788 | 0.808 | 0.805 |
| Pair accuracy | 0.000 | 0.118 | 0.000 | 0.000 | 0.000 | 0.444 | 0.556 | 0.575 |

ML V2 finds the exact conflicting pair in 179 of the 322 contradictory stories, compared with 143 for ML V1. Its F1 is higher than ML V1's but still slightly below All yes (0.808 vs 0.809). With the lower threshold it marks 433 of the 474 stories as contradictory, including 128 of the 152 plausible stories.

ML V3 finds the exact conflicting pair in 185 stories. Its F1 is about the same as ML V2's (0.805 vs 0.808). It marks 416 stories as contradictory, including 119 of the 152 plausible stories. On the held-out training stories, ML V3 also has higher pair accuracy than ML V2 at the same threshold (0.581 vs 0.551) and about the same F1 (0.808 vs 0.805).

ML V2 at different thresholds on the held-out training stories (five folds). We chose the threshold from this table:

| Threshold | Accuracy | Precision | Recall | F1 | Pair accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.688 | 0.696 | 0.962 | 0.808 | 0.569 |
| 0.30 | 0.693 | 0.712 | 0.926 | 0.805 | 0.551 |
| 0.40 | 0.697 | 0.727 | 0.890 | 0.800 | 0.530 |
| 0.50 | 0.686 | 0.734 | 0.847 | 0.787 | 0.511 |
| 0.60 | 0.670 | 0.745 | 0.784 | 0.764 | 0.477 |
| 0.70 | 0.657 | 0.764 | 0.721 | 0.741 | 0.455 |

ML V2 at the same thresholds on the development set:

| Threshold | Accuracy | Precision | Recall | F1 | Pair accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.692 | 0.696 | 0.972 | 0.811 | 0.562 |
| 0.30 | 0.694 | 0.704 | 0.947 | 0.808 | 0.556 |
| 0.40 | 0.692 | 0.719 | 0.898 | 0.798 | 0.540 |
| 0.50 | 0.696 | 0.733 | 0.870 | 0.795 | 0.528 |
| 0.60 | 0.690 | 0.745 | 0.826 | 0.784 | 0.512 |
| 0.70 | 0.675 | 0.768 | 0.748 | 0.758 | 0.472 |

A lower threshold gives higher recall, F1 and pair accuracy, but the model then marks almost every story as contradictory. A higher threshold gives higher precision and lowers the other metrics.

## What We Learned

The ML system performs better than our rule-based versions on the development set. It detects 276 out of 322 contradictory story instances and correctly identifies the conflicting pair in 144 instances. However, its F1 score is only slightly higher than the All yes baseline.

The main problem is false positives. The ML system incorrectly marks 226 consistent story instances as contradictory and misses 46 contradictions. It also predicts the wrong sentence pair in 132 of the contradictions it detects.

For example, a story describes someone adding cocoa mix to hot milk and then drinking hot chocolate. This is a normal change, but the model predicts a contradiction. This shows a limitation of comparing sentences independently, although we have not confirmed which features caused this error.

Our results show progress on both parts of our original research question. The ML system improves story classification accuracy from 50.0% to 57.8% and exact sentence-pair accuracy from 0% for V1–V3 to 44.7%. It also performs better at localization than the All yes baseline (11.8%). However, the overall classification performance is still limited. We have not yet established whether full-story state tracking improves ML performance. These findings are based on the development set only.

When each story is counted once, most of the ML system's advantage over All yes in detecting contradictions disappears (accuracy 0.688 vs 0.679, F1 0.788 vs 0.809). Its advantage in finding the conflicting pair remains (0.444 vs 0.118).

ML V2 improves localization more than detection. Pair accuracy rises from 0.444 to 0.556, but accuracy and F1 stay close to the All yes baseline. The new features help the model choose the right pair of sentences, but it still cannot reliably tell a consistent story from a contradictory one.

ML V3 continues the same pattern. The sentence embeddings raise pair accuracy to 0.575, but F1 does not improve. The embeddings help the model see which sentences are related, but they do not tell it what an action requires. For example, ML V3 still misses a story where a chair is broken and then someone sits in it.

## How to Run

Keep the Python files and TRIP dataset files in the same project folder. Python 3.10 or newer is recommended.

Install the required library:

```bash
python3 -m pip install -r requirements_ml.txt
```

Train the ML classifier and compare it with the rule-based versions on the development set:

```bash
python3 train_ml.py trip-ClozeTrain.jsonl trip-ClozeDev.jsonl
```

To count each story once, use the unique files instead:

```bash
python3 train_ml.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

To train ML V2 and compare it with ML V1 and the rule-based versions:

```bash
python3 train_ml_V2.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

The default threshold for ML V2 is 0.3. To try another one, add `--threshold 0.4`.

To train ML V3 and compare it with ML V1 and ML V2:

```bash
python3 train_ml_V3.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

The first run downloads the sentence embedding model (about 80 MB), so it needs an internet connection.

The unique files are already in the repository. To rebuild them from the trip-Cloze files:

```bash
python3 make_unique_trip.py
```

To run the rule-based evaluation separately:

```bash
python3 evaluate_V3.py trip-ClozeDev.jsonl
```

## References

- Storks et al. (2021). [Tiered Reasoning for Intuitive Physics: Toward Verifiable Commonsense Language Understanding](https://aclanthology.org/2021.findings-emnlp.422/). We use their TRIP dataset and conflict annotations. Their work also provides background for physical state reasoning.
- Dalvi et al. (2018). [Tracking State Changes in Procedural Text: A Challenge Dataset and Models for Process Paragraph Comprehension](https://aclanthology.org/N18-1144/). This paper inspired our entity state tracking approach. We did not use their dataset or model code.
- Reimers and Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). We use a pretrained model from their sentence-transformers library for the ML V3 features.
- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). We use scikit-learn's logistic regression and DictVectorizer.