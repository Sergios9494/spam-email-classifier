import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ── Dataset ────────────────────────────────────────────────────────────────────
data = {
    "text": [
        "Win a free iPhone now",
        "Lowest price for your meds",
        "Meeting at 10am tomorrow",
        "Project deadline is next week",
        "Claim your lottery prize today",
        "Your invoice is attached",
        "Urgent: Reset your password",
        "Lunch at the canteen?",
        "Congratulations, you won money",
        "Reminder: doctor's appointment",
    ],
    "label": [
        "spam", "spam", "ham", "ham", "spam",
        "ham",  "spam", "ham", "spam", "ham",
    ],
}

df = pd.DataFrame(data)
X, y = df["text"], df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ── Pipelines ──────────────────────────────────────────────────────────────────
def make_pipeline(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", clf),
    ])

models = {
    "Naive Bayes":         make_pipeline(MultinomialNB()),
    "Logistic Regression": make_pipeline(LogisticRegression(max_iter=1000)),
    "SVM":                 make_pipeline(LinearSVC(max_iter=1000)),
}

# ── Cross-validation & evaluation ─────────────────────────────────────────────
print("=" * 60)
print("  MODEL COMPARISON")
print("=" * 60)

# 3 folds — dataset is small so we keep folds manageable
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
results = {}

for name, pipe in models.items():
    cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    preds     = pipe.predict(X_test)
    test_acc  = accuracy_score(y_test, preds)
    results[name] = {
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std(),
        "test_acc": test_acc,
        "preds":    preds,
    }
    print(f"\n{name}")
    print(f"  CV Accuracy : {cv_scores.mean():.2f} ± {cv_scores.std():.2f}")
    print(f"  Test Accuracy: {test_acc:.2f}")
    print(classification_report(y_test, preds))

# ── Pick best model ────────────────────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["test_acc"])
best_pipe  = models[best_name]
best_preds = results[best_name]["preds"]
print(f"Best model: {best_name}  (test acc = {results[best_name]['test_acc']:.2f})")

# ── Confusion Matrix heatmap ───────────────────────────────────────────────────
cm = confusion_matrix(y_test, best_preds, labels=["spam", "ham"])
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["spam", "ham"],
    yticklabels=["spam", "ham"],
)
plt.title(f"Confusion Matrix — {best_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved → confusion_matrix.png")

# ── Top spam / ham keywords (Naive Bayes feature log-probs) ───────────────────
print("\n" + "=" * 60)
print("  TOP KEYWORDS — Naive Bayes")
print("=" * 60)

nb_pipe  = models["Naive Bayes"]
tfidf    = nb_pipe.named_steps["tfidf"]
nb_clf   = nb_pipe.named_steps["clf"]
features = tfidf.get_feature_names_out()

for i, cls in enumerate(nb_clf.classes_):
    top_idx   = np.argsort(nb_clf.feature_log_prob_[i])[-10:]
    top_words = [features[j] for j in reversed(top_idx)]
    print(f"\n  Top {cls.upper():4s} words: {', '.join(top_words)}")

# ── Save best model ────────────────────────────────────────────────────────────
joblib.dump(best_pipe, "spam_classifier.pkl")
print("\nModel saved → spam_classifier.pkl")

# ── Demo predictions ───────────────────────────────────────────────────────────
samples = [
    "Congratulations, you won free tickets",
    "Let's meet for lunch tomorrow",
    "Urgent: verify your account immediately",
    "Project meeting scheduled next week",
]

print("\n── Demo ─────────────────────────────────────────────────")
for s, p in zip(samples, best_pipe.predict(samples)):
    print(f"  {p.upper():4s} │ {s}")

# ── Interactive mode ───────────────────────────────────────────────────────────
print("\n── Interactive Mode (type 'quit' to exit) ───────────────")
while True:
    try:
        msg = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if msg.lower() in ("quit", "exit", "q"):
        break
    if msg:
        pred = best_pipe.predict([msg])[0]
        print(f"    → {pred.upper()}")
