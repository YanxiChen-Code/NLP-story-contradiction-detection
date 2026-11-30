Contradiction Detection in Short Stories

Project Overview

This is our NLP final project. Our research question is: Can a model be trained to detect events in a short story that contradict what has already been established and identify where the contradiction occurs?

Our goal is to develop a system that takes a short story as input, detects whether it contains a contradiction, and identifies the two sentences involved. We are starting with simple rule-based methods before moving to more advanced NLP approaches. Currently, we focus on contradictions related to object locations and physical states.

Development Progress

Version 1 - Basic Rule-Based Detector

File: `Contradiction_Detector_V1.py`

In Version 1, we created a simple contradiction detector using regular expressions and predefined lists of objects and locations. The program compares location facts from different sentences and checks whether the same object appears in different locations. It also has a basic rule for recognizing movement verbs.

For example:

Sentence 1: Anna left her phone at home.
Sentence 2: Anna checked her phone on the train.

The program flags these two sentences as a contradiction because the phone appears in two different locations without a recognized explanation.

Version 1 was mainly used to test our initial idea. Its interactive program only accepts two sentences, although the detection function can process more. It does not keep track of an object's latest state or evaluate its predictions on a dataset.

Version 2 - Basic Entity State Tracking

Files: `Contradiction_Detector_V2.py` and `evaluate_V2.py`

In Version 2, we kept the rule-based approach but made several changes to address the limitations of Version 1.

Expanded vocabulary: Added more common objects and locations, such as cups, doors, windows, and refrigerators.

Multiple-sentence input:The interactive program can now accept an entire short story and identify conflicting sentence pairs.

State tracking: Added a dictionary called `memory` to store the latest known location or physical state of each object. Instead of comparing all previous facts, the program compares a new fact with the latest known fact for the same property.

Movement and state changes: Added rules to update an object's location or state when an explicit action occurs. If an object is moved but its new location is unknown, the program removes its previous location from memory.

Physical states: Added support for broken/intact, open/closed, wet/dry, empty/full, and clean/dirty states.

Simple safeguards: The program skips sentences containing certain negation or hypothetical words, or multiple distinct recognized objects, to reduce incorrect fact extraction.

Dataset evaluation: Added an evaluation script designed to load TRIP data, compare Version 1 and Version 2 using the same stories, and calculate evaluation metrics.

Example 1: Valid location change

The book was on the table.
Anna moved the book to the shelf.
The book was on the shelf.

Version 1 may report a contradiction between sentences 1 and 3. Version 2 updates the book's location after sentence 2, so it does not report a contradiction in this example.

Example 2: Physical state contradiction

The cup was empty.
Mary sat down.
The cup was full.

Version 2 flags sentences 1 and 3 as a potential contradiction because the cup changes from empty to full without a recognized action explaining the change. If sentence 2 is changed to "Mary filled the cup," the program recognizes the state change and does not flag the pair.

These are examples of how our rules work. An unexplained change is not always a real contradiction, since some actions may be left out of a story.

Dataset

We selected the TRIP (Tiered Reasoning for Intuitive Physics) dataset from Storks et al. (2021), which was also mentioned in our project proposal.

TRIP contains pairs of short stories, where one story is plausible and the other is implausible. It also provides annotations for conflicting sentence pairs. For our project, we treat implausible stories as positive examples of contradictions and plausible stories as negative examples. This is an approximation of our task because TRIP focuses on physical commonsense reasoning.

For Version 2, we plan to use the Cloze portion of TRIP. We will use the training split to develop our rules and the development split to evaluate them and analyze errors. We will keep the test split separate until the final evaluation.

The detector only receives the story sentences. The correct labels and sentence pairs are used by the evaluation script, not by the detector itself.

Dataset: [TRIP on Hugging Face](https://huggingface.co/datasets/sled-umich/TRIP)

Evaluation

The evaluation script compares both versions on the same story instances using the following metrics:

Accuracy: the percentage of correctly classified stories.
Precision: the percentage of predicted contradictions that are correct.
Recall: the percentage of actual contradictions that are detected.
F1-score: the harmonic mean of precision and recall.
Sentence pair accuracy: the percentage of gold-positive stories where both predicted sentence indices match an annotated conflict pair.

For sentence pair accuracy, we use the predicted pair with the earliest second sentence, breaking ties using the earliest first sentence. If the program misses a contradiction, it also counts as a localization failure. Both versions use the same evaluation rule.

We also examine false positives, false negatives, and localization errors to understand which parts of the algorithm need improvement.


Preliminary Results

Run 1: Version 2: Preliminary Evaluation

We tested Version 1 and Version 2 on the first 30 pairs of the TRIP Cloze training dataset, which contain 60 story instances in total.

| Metric | V1 | V2 |
|---|---:|---:|
| Accuracy | 0.500 | 0.500 |
| Precision | 0.000 | 0.000 |
| Recall | 0.000 | 0.000 |
| F1-score | 0.000 | 0.000 |
| Sentence Pair Accuracy | 0.000 | 0.000 |

Both versions failed to detect any contradictions in this experiment. The accuracy of 50% is because half of the stories are consistent, and both versions classified all stories as consistent.

Although Version 2 performs better on some simple examples that we constructed, it does not show an improvement on this initial sample of the TRIP dataset.

After examining one of the false negatives, we found several possible problems:

1.The object dictionary is too limited to recognize many entities.
2.The program only supports a few types of physical states.
3.The regular expressions cannot recognize different sentence structures.
4.The program lacks commonsense knowledge about actions and their effects.

For example, one story describes a person putting soup in a microwave and later eating cold soup. Our program fails to detect this contradiction because it does not recognize the entity, its temperature, or the expected effect of using a microwave.

This experiment shows that simply tracking object states is not enough if the program cannot correctly extract the relevant information from the sentences.

For the next version, we plan to improve entity recognition and state extraction before introducing more complicated contradiction detection methods.

Dataset reference: Storks et al. (2021), *Tiered Reasoning for Intuitive Physics: Toward Verifiable Commonsense Language Understanding*.
https://aclanthology.org/2021.findings-emnlp.422/


How to Run

Python 3.10 or newer is recommended. No external Python packages are required for the current versions.

Run Version 1:

```bash
python3 Contradiction_Detector_V1.py
```

Run Version 2:

```bash
python3 Contradiction_Detector_V2.py
```

For Version 2, enter one sentence per line and press Enter on an empty line to finish the story. The program displays extracted facts, detected conflicts, and the reasons for those conflicts.

To evaluate both versions, download `trip-ClozeTrain.jsonl` and `trip-ClozeDev.jsonl` from the [TRIP dataset repository](https://huggingface.co/datasets/sled-umich/TRIP/tree/main) and place them in the project folder.

Run a small experiment using the first 30 paired training examples (60 story instances):

```bash
python3 evaluate_V2.py trip-ClozeTrain.jsonl --limit 30
```

Run the full development split:

```bash
python3 evaluate_V2.py trip-ClozeDev.jsonl
```

Suggested folder structure:

```text
NLP_Final_Project/
├── README.md
├── Contradiction_Detector_V1.py
├── Contradiction_Detector_V2.py
├── evaluate_V2.py
├── trip-ClozeTrain.jsonl
└── trip-ClozeDev.jsonl
```

References and External Work

The following papers are directly relevant to the current implementation:

1. Storks et al. (2021). *Tiered Reasoning for Intuitive Physics: Toward Verifiable Commonsense Language Understanding*. Findings of EMNLP 2021. [Paper](https://aclanthology.org/2021.findings-emnlp.422/) | [Dataset](https://huggingface.co/datasets/sled-umich/TRIP). We use the TRIP dataset and its annotations for our evaluation setup. We do not use the authors' model or source code.
2. Dalvi et al. (2018). *Tracking State Changes in Procedural Text: A Challenge Dataset and Models for Process Paragraph Comprehension*. NAACL 2018. [Paper](https://aclanthology.org/N18-1144/). The paper, which was already included in our proposal, provides inspiration for tracking entity states across sentences. We do not use the ProPara dataset or the authors' model implementation.

The other papers listed in our project proposal are related work for possible future versions but are not directly used in Version 2.
