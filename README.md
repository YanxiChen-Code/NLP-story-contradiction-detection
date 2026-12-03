# Contradiction Detection in Short Stories

## Project Overview

This is our NLP final project. Our goal is to determine whether a short story contains a contradiction and identify the two sentences that conflict with each other.

**Research question:** Can a model be trained to detect events in a short story that contradict what has already been established and identify where the contradiction occurs?

We started with rule-based methods and then moved to machine learning because our rules could not detect most contradictions in the dataset.

**Summary of results:** Our rule-based versions detected almost none of the contradictions in TRIP. Our machine learning versions improved steadily at finding the two conflicting sentences: on the test set, ML V1 finds the exact pair in 42% of the contradictory stories and ML V4 in 67%. Detecting whether a story has a contradiction at all improved much less: ML V4 reaches 0.718 accuracy on the test set, only slightly above the 0.696 from always predicting a contradiction.

## Dataset

We use the TRIP dataset (Storks et al., 2021). It contains pairs of plausible and implausible stories, with annotations for the conflicting sentences. We treat implausible stories as contradictory and plausible stories as consistent.

- `trip-ClozeTrain.jsonl`: training and rule development.
- `trip-ClozeDev.jsonl`: development and evaluation during the project.
- `trip-ClozeTest.jsonl`: final evaluation. We used it only at the end, in its unique form (`trip-UniqueTest.jsonl`), and not to choose any setting.

Our first experiments counted repeated stories within a split separately. Our later experiments count each story once, as explained below.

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

On the unique development file, always predicting a contradiction scores 0.679 accuracy (322 of 474), compared with 0.500 when repeats are counted. Our main results below use the unique files. The earlier results with repeated stories are shown after them.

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

For each story, the model scores all sentence pairs and selects the pair with the highest conflict score. If the score is at least 0.5, the story is marked as contradictory. ML V1 only compares two sentences at a time; it does not use full-story state tracking.

### Machine learning V2

ML V2 (`train_ml_V2.py`) is the same logistic regression model as ML V1 with three more kinds of features and a lower threshold.

- Sentence positions: TRIP stores each story as a list of sentences, usually five, which we number from 0. For each pair, `i` is the position of the earlier sentence, `j` is the position of the later one, and `gap` is how far apart they are. For example, the first and fourth sentences give `i=0`, `j=3` and `gap=3`. These features only describe where the two sentences are, not what they say. The last two sentences, (3, 4), are the most common annotated conflict in the training data (208 of 929 conflicting pairs), so these features let the model learn that pairs near the end are more likely to conflict. ML V1 could not use this.
- Word endings: we remove `-ing`, `-ed`, `-es` and `-s` so that words such as "breaks" and "breaking" count as the same word. This is a simple rule, so it does not handle irregular forms such as "broke".
- Shared words: ML V1 only knew how many words two sentences share. ML V2 also has a feature for each shared word, such as `shared=glass`.

We also changed the threshold from 0.5 to 0.2. We chose it on the development set, as described under Choosing the thresholds and epochs.

### Machine learning V3

ML V3 (`train_ml_V3.py`) keeps all the ML V2 features and adds sentence embeddings. We use the pretrained `all-MiniLM-L6-v2` model from the sentence-transformers library, which turns each sentence into 384 numbers. Sentences with similar meanings get similar numbers, even when they use different words.

For each pair of sentences we add the embedding of the first sentence, the embedding of the second sentence, the absolute difference between them, and their similarity score. The classifier is still logistic regression. The threshold is 0.2, also chosen on the development set.

### Machine learning V4

ML V4 (`train_ml_V4.py`) does not use logistic regression. It fine-tunes a small pretrained transformer model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that reads two pieces of text together. In ML V3 the pretrained model is used as it is and reads one sentence at a time. In ML V4 the model is trained on our data and reads both sentences together.

For each pair of sentences, the input is the whole story followed by the two sentences being compared, and the output is one conflict score. We train the model for five epochs (passes over the training pairs) and give the conflicting class extra weight, as in the earlier versions. The pair with the highest score is the prediction, and the story is marked as contradictory if that score is at least 0.7.

ML V4 trains on all 1,168 training stories. We chose the number of epochs and the threshold on the development set, as described under Choosing the thresholds and epochs.

## Development Set Results

These results use `trip-UniqueTrain.jsonl` for training and `trip-UniqueDev.jsonl` for evaluation (474 stories: 152 plausible and 322 implausible). ML V1 uses a threshold of 0.5, ML V2 and ML V3 use 0.2, and ML V4 uses 0.7. AUC is explained in the next section.

| Metric | All no | All yes | V1 | V2 | V3 | ML V1 | ML V2 | ML V3 | ML V4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.321 | 0.679 | 0.321 | 0.321 | 0.321 | 0.688 | 0.692 | 0.692 | 0.709 |
| Precision | 0.000 | 0.679 | 0.000 | 0.000 | 0.000 | 0.731 | 0.696 | 0.697 | 0.706 |
| Recall | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.854 | 0.972 | 0.966 | 0.978 |
| F1 | 0.000 | 0.809 | 0.000 | 0.000 | 0.000 | 0.788 | 0.811 | 0.810 | 0.820 |
| Pair accuracy | 0.000 | 0.118 | 0.000 | 0.000 | 0.000 | 0.444 | 0.562 | 0.584 | 0.699 |
| AUC | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.656 | 0.685 | 0.700 | 0.740 |

All no always predicts consistent. All yes always predicts contradictory and guesses the first two sentences for localization. Pair accuracy counts exact matches to any annotated conflicting pair out of all implausible stories, including missed contradictions.

The table below shows how many stories each ML version marks as contradictory and how many contradictions it locates exactly.

| | ML V1 | ML V2 | ML V3 | ML V4 |
| --- | ---: | ---: | ---: | ---: |
| Stories marked as contradictory (of 474) | 376 | 450 | 446 | 446 |
| Plausible stories marked as contradictory (of 152) | 101 | 137 | 135 | 131 |
| Conflicting pair located exactly (of 322) | 143 | 181 | 188 | 225 |

The rule-based versions detect no contradictions on the development set. Their accuracy is 0.321 because they always predict consistent and only 152 of the 474 stories are plausible.

### Detection without a threshold (AUC)

Accuracy, precision, recall and F1 all depend on the threshold. At the thresholds above, every ML version marks most stories as contradictory, so these metrics stay close to All yes and do not show whether one version separates the two kinds of story better than another.

AUC does not use a threshold. Each story's score is the score of its highest-scoring pair. AUC is the chance that a randomly chosen contradictory story gets a higher score than a randomly chosen plausible story. A value of 0.5 is the same as guessing and 1.0 is perfect. The AUC row of the results table gives the AUC of each system on the development set.

The baselines and the rule-based versions do not produce a score, only a yes or no answer, so we use 1 for yes and 0 for no. All no and All yes give every story the same answer, so every comparison is a tie and their AUC is exactly 0.5. The rule-based versions mark no development stories as contradictory, so their AUC is also 0.5.

AUC rises with each ML version: 0.656, 0.685, 0.700 and 0.740. The scores of each new version separate contradictory stories from plausible ones a little better than the version before it.

### Choosing the thresholds and epochs

We chose the thresholds for ML V2, ML V3 and ML V4 and the number of epochs for ML V4 on the development set. ML V1 keeps the default threshold of 0.5.

For ML V2 and ML V3 we compared thresholds from 0.2 to 0.7:

| Threshold | ML V2 accuracy | ML V2 F1 | ML V2 pair accuracy | ML V3 accuracy | ML V3 F1 | ML V3 pair accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.692 | 0.811 | 0.562 | 0.692 | 0.810 | 0.584 |
| 0.30 | 0.694 | 0.808 | 0.556 | 0.696 | 0.805 | 0.575 |
| 0.40 | 0.692 | 0.798 | 0.540 | 0.692 | 0.796 | 0.559 |
| 0.50 | 0.696 | 0.795 | 0.528 | 0.692 | 0.787 | 0.553 |
| 0.60 | 0.690 | 0.784 | 0.512 | 0.690 | 0.778 | 0.540 |
| 0.70 | 0.675 | 0.758 | 0.472 | 0.679 | 0.758 | 0.512 |

A lower threshold gives higher F1 and pair accuracy, but the model then marks almost every story as contradictory. Accuracy changes very little. We use 0.2 for both versions, which has the highest F1 and the highest pair accuracy. The differences between 0.2 and 0.3 are small.

For ML V4 we trained for eight epochs on all the training stories and evaluated on the development set after each epoch. The full output is in `dev_tuning_output.txt`. The last table in that file was printed before the final settings were chosen, so it does not match the results above.

| Epoch | Training loss | AUC | Pair accuracy at 0.5 | Best accuracy (threshold) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2507 | 0.613 | 0.503 | 0.679 (0.5) |
| 2 | 0.8984 | 0.652 | 0.640 | 0.684 (0.5) |
| 3 | 0.6878 | 0.693 | 0.668 | 0.694 (0.7) |
| 4 | 0.5311 | 0.676 | 0.658 | 0.694 (0.7) |
| 5 | 0.4167 | 0.740 | 0.702 | 0.717 (0.8) |
| 6 | 0.3674 | 0.722 | 0.668 | 0.715 (0.8) |
| 7 | 0.3053 | 0.720 | 0.668 | 0.709 (0.8) |
| 8 | 0.2386 | 0.739 | 0.665 | 0.705 (0.7) |

The training loss falls with every epoch, but the development results stop improving after epoch 5, which has the highest AUC and the highest pair accuracy. We use five epochs. The results do not change smoothly (epoch 4 is lower than epoch 3), so part of the difference between epochs is chance.

This table shows ML V4 after epoch 5 on the development set at each threshold:

| Threshold | Accuracy | Precision | Recall | F1 | Pair accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.692 | 0.690 | 0.991 | 0.814 | 0.702 |
| 0.70 | 0.709 | 0.706 | 0.978 | 0.820 | 0.699 |
| 0.80 | 0.717 | 0.726 | 0.938 | 0.818 | 0.680 |
| 0.90 | 0.713 | 0.747 | 0.873 | 0.805 | 0.655 |
| 0.95 | 0.690 | 0.769 | 0.776 | 0.773 | 0.590 |
| 0.97 | 0.692 | 0.826 | 0.693 | 0.753 | 0.540 |
| 0.98 | 0.650 | 0.842 | 0.596 | 0.698 | 0.475 |
| 0.99 | 0.559 | 0.884 | 0.404 | 0.554 | 0.366 |

We use 0.7, which has the highest F1, the same rule as for ML V2 and ML V3. Its pair accuracy is almost the same as at 0.5. A threshold of 0.8 has slightly higher accuracy (0.717) but lower pair accuracy.

Because these settings were chosen on the development set, the development results are probably a little higher than the results on new stories. This applies most to ML V4, which had two settings chosen. The test set results below were not used to choose anything.

### Earlier results with repeated stories

Our first results used the trip-Cloze files, where a plausible story is counted again for every line it appears on. Only ML V1 existed at that point.

| Metric | All no | All yes | V1 | V2 | V3 | ML V1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.578 |
| Precision | 0.000 | 0.500 | 0.000 | 0.000 | 0.000 | 0.550 |
| Recall | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.857 |
| F1 | 0.000 | 0.667 | 0.000 | 0.000 | 0.000 | 0.670 |
| Pair accuracy | 0.000 | 0.118 | 0.000 | 0.000 | 0.000 | 0.447 |

ML V1 performs better than our rule-based versions on the development set. It detects 276 out of 322 contradictory story instances and correctly identifies the conflicting pair in 144 instances. However, its F1 score is only slightly higher than the All yes baseline.

The main problem is false positives. ML V1 incorrectly marks 226 consistent story instances as contradictory and misses 46 contradictions. It also predicts the wrong sentence pair in 132 of the contradictions it detects.

For example, a story describes someone adding cocoa mix to hot milk and then drinking hot chocolate. This is a normal change, but the model predicts a contradiction. This shows a limitation of comparing sentences independently, although we have not confirmed which features caused this error.

On those files, ML V1 improves story classification accuracy from 50.0% to 57.8% and exact sentence-pair accuracy from 0% for V1–V3 to 44.7%. It also performs better at localization than the All yes baseline (11.8%).

When each story is counted once, most of that advantage in detecting contradictions disappears. The repeated stories were all plausible, so counting them separately made the two classes look balanced (322 plausible and 322 implausible story instances). With each story counted once, 68% of the stories are contradictory and All yes is a strong baseline.

## Test Set Results

After all the versions, thresholds and the number of epochs were fixed, we ran every system on `trip-UniqueTest.jsonl` (504 stories: 153 plausible and 351 implausible). The test set was not used to choose any setting. The models were trained on `trip-UniqueTrain.jsonl` exactly as for the development results. The full output is in `test_set_output.txt`.

| Metric | All no | All yes | V1 | V2 | V3 | ML V1 | ML V2 | ML V3 | ML V4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accuracy | 0.304 | 0.696 | 0.304 | 0.308 | 0.321 | 0.687 | 0.698 | 0.704 | 0.718 |
| Precision | 0.000 | 0.696 | 0.000 | 1.000 | 0.909 | 0.738 | 0.708 | 0.714 | 0.719 |
| Recall | 0.000 | 1.000 | 0.000 | 0.006 | 0.028 | 0.852 | 0.966 | 0.960 | 0.977 |
| F1 | 0.000 | 0.821 | 0.000 | 0.011 | 0.055 | 0.791 | 0.817 | 0.819 | 0.829 |
| Pair accuracy | 0.000 | 0.088 | 0.000 | 0.006 | 0.017 | 0.422 | 0.538 | 0.604 | 0.670 |
| AUC | 0.500 | 0.500 | 0.500 | 0.503 | 0.511 | 0.618 | 0.644 | 0.676 | 0.732 |

The test results agree with the development results. Pair accuracy and AUC rise with each ML version. For ML V4 the test values are a little lower than its development values (pair accuracy 0.670 vs 0.699, AUC 0.732 vs 0.740). We expected this, because its number of epochs and its threshold were chosen on the development set. ML V4 finds the exact conflicting pair in 235 of the 351 contradictory stories.

On the test set ML V4 is slightly above All yes at its threshold of 0.7 (accuracy 0.718 vs 0.696, F1 0.829 vs 0.821). The difference is 11 stories out of 504, so we do not treat it as strong evidence.

The rule-based versions detect a few contradictions on the test set, which they did not on the development set. V3 marks 11 stories as contradictory and 10 of them are correct. V2 marks 2 and both are correct. The rules are precise, but they apply to very few stories.

Note on `test_set_output.txt`: this file changed during the project. Our first test run used an earlier setup, in which ML V4 was trained on 1,055 of the training stories, the other 113 were used to compare its settings, and ML V2 and ML V3 used a threshold of 0.3. We later decided to choose all the settings on the development set instead. This changed the number of epochs and the thresholds, so we ran the test set again with the final settings. We did not make this change because of the test results, and the results changed very little: for ML V4, accuracy went from 0.716 to 0.718, pair accuracy from 0.675 to 0.670 and AUC from 0.737 to 0.732.

## What We Learned

Across ML V1 to ML V4, localization improved with every version. Pair accuracy rose from 0.444 to 0.699, so ML V4 finds the exact conflicting pair in 225 of the 322 contradictory stories.

Detection improved less. At the chosen thresholds, accuracy stayed between 0.69 and 0.71 and F1 stayed close to All yes, because every version marks most stories as contradictory. ML V4 still marks 131 of the 152 plausible development stories as contradictory. AUC shows that the scores did get better at separating the two kinds of story (0.656 to 0.740 on the development set), but 0.740 is only about halfway between guessing and perfect.

Each change added a different kind of information. The position and shared word features in ML V2 help the model choose between pairs. The sentence embeddings in ML V3 help it see which sentences are related, but they do not tell it what an action requires. For example, ML V3 misses a story where a chair is broken and then someone sits in it. Fine-tuning in ML V4 lets the model read the two sentences together, which raised pair accuracy from 0.584 to 0.699.

ML V4 still makes both kinds of error. In one test story Ryan turns off the shower and then washes himself with soap. ML V4 marks the story as contradictory but chooses the third and fifth sentences instead of the second and third. In another test story, which is plausible, Tom smashes a radio on the floor and then gives a box to his wife, and ML V4 marks these two sentences as a conflict.

Our results show clear progress on the second part of our research question, identifying where a contradiction occurs. For the first part, detecting whether a story has a contradiction, the progress is small: the scores improve, but at its chosen threshold our best model is only a little better than always predicting a contradiction (11 more test stories correct out of 504). We have not yet established whether full-story state tracking improves ML performance. The paragraphs above describe the development set unless they say otherwise. The test set shows the same pattern.

## How to Run

Keep the Python files and TRIP dataset files in the same project folder. Python 3.10 or newer is recommended.

Install the required libraries:

```bash
python3 -m pip install -r requirements_ml.txt
```

Train ML V1 and compare it with the rule-based versions on the development set:

```bash
python3 train_ml.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

To reproduce the earlier results with repeated stories, use the trip-Cloze files instead:

```bash
python3 train_ml.py trip-ClozeTrain.jsonl trip-ClozeDev.jsonl
```

To train ML V2 and compare it with ML V1 and the rule-based versions:

```bash
python3 train_ml_V2.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

The default threshold for ML V2 is 0.2. To try another one, add `--threshold 0.4`.

To train ML V3 and compare it with ML V1 and ML V2:

```bash
python3 train_ml_V3.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

The ML V2 and ML V3 scripts also print their results at each threshold from 0.2 to 0.7. These are the numbers in the table under Choosing the thresholds and epochs.

To fine-tune ML V4 and compare it with ML V1, ML V2 and ML V3:

```bash
python3 train_ml_V4.py trip-UniqueTrain.jsonl trip-UniqueDev.jsonl
```

ML V4 uses PyTorch and the transformers library, which are installed together with sentence-transformers. It trains for 5 epochs by default, which takes several minutes. To change this, add `--epochs 3`. To try another threshold, add `--threshold 0.9`. To print the results on the evaluation file after every epoch, add `--show-epochs`. We made `dev_tuning_output.txt` with `--epochs 8 --show-epochs`. The script also prints the AUC for ML V1 to ML V4.

To print the AUC of the baselines and the rule-based versions on the development and test stories:

```bash
python3 auc_rule_based.py
```

To reproduce the test set results, use the test file as the second argument:

```bash
python3 train_ml_V4.py trip-UniqueTrain.jsonl trip-UniqueTest.jsonl
```

The first run of ML V3 and of ML V4 downloads a pretrained model (about 80 to 90 MB each), so it needs an internet connection.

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
- Wang et al. (2020). [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957). ML V4 fine-tunes a pretrained MiniLM model, [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2).
- Wolf et al. (2020). [Transformers: State-of-the-Art Natural Language Processing](https://aclanthology.org/2020.emnlp-demos.6/). We use the transformers library to load and fine-tune the ML V4 model.
- Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). We use scikit-learn's logistic regression and DictVectorizer.