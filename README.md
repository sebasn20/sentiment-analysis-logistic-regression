# Sentiment Analysis on Social Media: Logistic Regression

CS 3793 (Artificial Intelligence) group research project. This repo contains
the Logistic Regression component, which classifies tweets as positive,
negative, or neutral using TF-IDF features. In the group project it was
compared against Naive Bayes and LSTM models built by my teammates on the
same data splits.

## Dataset
- [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
  (14,402 tweets, human-labeled: about 63% negative, 21% neutral, 16% positive)

The group shared one set of stratified train/validation/test splits
(10,081 / 2,160 / 2,161 tweets) so all models are directly comparable.
Data files are not included in this repo. Place the three split files in
`data/airline_splits/` as `train.csv`, `validation.csv`, and `test.csv`.

## Method
1. **Cleaning:** lowercase, remove links and @mentions, expand contractions
   (isn't to is not), keep negation words, strip leftover punctuation.
2. **Features:** TF-IDF, fit on the training split only.
3. **Model:** scikit-learn Logistic Regression.
4. **Tuning:** compared class weights, regularization strength (C), word pairs,
   and minimum word frequency on the validation set. Balanced class weights
   worked best.
5. **Evaluation:** accuracy, precision, recall, and F1, with macro F1 as the
   headline metric because the classes are imbalanced. The test set was used
   once for the final score.

## Results

| Model | Split | Accuracy | Macro F1 | Neutral recall | Positive recall |
|---|---|---|---|---|---|
| Baseline | Validation | 0.794 | 0.716 | 0.48 | 0.61 |
| Balanced class weights | Validation | 0.787 | 0.742 | 0.68 | 0.76 |
| **Balanced class weights (final)** | **Test** | **0.776** | **0.732** | 0.67 | 0.78 |

Confusion matrix (test set): `results/airline_sentiment.png`

For context, a teammate's LSTM scored 0.734 macro F1 on the same test set.

**Key findings**
- The baseline favored the majority (negative) class. Balanced class weights
  raised neutral recall from 0.48 to 0.68 and positive recall from 0.61 to
  0.76, at a small cost to negative recall.
- Word pairs (bigrams) lowered macro F1, so the final model uses single words.
- Nearly 80% of test errors involve the neutral class, often complaints
  phrased as questions. Sarcasm is another limitation, since a bag-of-words
  model cannot read tone.

## Project structure
```
src/
  preprocess.py        text cleaning function
  load_and_clean.py    cleans the three splits
  train_baseline.py    baseline model
  tune_model.py        hyperparameter experiments (validation set)
  final_model.py       final model, test results, confusion matrix
  error_analysis.py    top words per class and misclassified tweets
results/               confusion matrix image
```

## Setup and usage
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd src
python load_and_clean.py
python final_model.py
```
Scripts use relative paths, so run them from the `src` folder.

## Status
Complete