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

On the unique development file, always predicting a contradiction scores 0.679 accuracy (322 of 474), compared with 0.500 when repeats are counted. The first results table below uses the trip-Cloze files, and the second uses the unique files.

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

These results use `trip-UniqueTrain.jsonl` (1,168 stories) for training and `trip-UniqueDev.jsonl` for evaluation (474 stories: 152 plausible and 322 implausible).

| Metric | All no | All yes | V1 | V2 | V3 | ML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.321 | 0.679 | 0.321 | 0.321 | 0.321 | 0.688 |
| Precision | 0.000 | 0.679 | 0.000 | 0.000 | 0.000 | 0.731 |
| Recall | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.854 |
| F1 | 0.000 | 0.809 | 0.000 | 0.000 | 0.000 | 0.788 |
| Pair accuracy | 0.000 | 0.118 | 0.000 | 0.000 | 0.000 | 0.444 |

Counting each story once, the ML system's accuracy is about the same as All yes (0.688 vs 0.679) and its F1 is lower (0.788 vs 0.809). It marks 376 of the 474 stories as contradictory, including 101 of the 152 plausible stories. Its pair accuracy barely changes, because only implausible stories are scored for localization and they are not repeated.

The rule-based versions still detect no contradictions. Their accuracy falls from 0.500 to 0.321 because they always predict consistent, and the plausible stories they get right were the repeated ones.

Training on the trip-Cloze file and evaluating on the unique development file gives almost the same ML results (accuracy 0.684, F1 0.786, pair accuracy 0.447), so the repeats mainly affected the evaluation, not the training.

## What We Learned

The ML system performs better than our rule-based versions on the development set. It detects 276 out of 322 contradictory story instances and correctly identifies the conflicting pair in 144 instances. However, its F1 score is only slightly higher than the All yes baseline.

The main problem is false positives. The ML system incorrectly marks 226 consistent story instances as contradictory and misses 46 contradictions. It also predicts the wrong sentence pair in 132 of the contradictions it detects.

For example, a story describes someone adding cocoa mix to hot milk and then drinking hot chocolate. This is a normal change, but the model predicts a contradiction. This shows a limitation of comparing sentences independently, although we have not confirmed which features caused this error.

Our results show progress on both parts of our original research question. The ML system improves story classification accuracy from 50.0% to 57.8% and exact sentence-pair accuracy from 0% for V1–V3 to 44.7%. It also performs better at localization than the All yes baseline (11.8%). However, the overall classification performance is still limited. We have not yet established whether full-story state tracking improves ML performance. These findings are based on the development set only.

When each story is counted once, most of the ML system's advantage over All yes in detecting contradictions disappears (accuracy 0.688 vs 0.679, F1 0.788 vs 0.809). Its advantage in finding the conflicting pair remains (0.444 vs 0.118).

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
- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). We use scikit-learn's logistic regression and DictVectorizer.