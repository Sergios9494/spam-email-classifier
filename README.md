# Spam Email Classifier

A machine learning pipeline that classifies messages as **spam** or **ham** (legitimate), built with scikit-learn.

## Features

- **3 models compared**: Naive Bayes, Logistic Regression, SVM
- **Cross-validation**: 3-fold stratified CV for reliable evaluation
- **Confusion matrix heatmap**: saved as `confusion_matrix.png`
- **Top keywords**: shows which words drive spam/ham predictions (Naive Bayes)
- **Model persistence**: best model saved as `spam_classifier.pkl`
- **Interactive mode**: type any message and get a live prediction

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python spam_classifier.py
```

The script will:
1. Train and compare all 3 models
2. Print cross-validation and test accuracy for each
3. Save the confusion matrix heatmap
4. Display top spam/ham keywords
5. Run demo predictions
6. Enter interactive mode for custom input

## Example Output

```
  SPAM │ Congratulations, you won free tickets
  HAM  │ Let's meet for lunch tomorrow
  SPAM │ Urgent: verify your account immediately
  HAM  │ Project meeting scheduled next week
```

## Tech Stack

- Python 3
- scikit-learn
- pandas / numpy
- matplotlib / seaborn
- joblib
