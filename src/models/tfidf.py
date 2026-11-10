"""Baseline TF-IDF + mô hình tuyến tính. Vectorizer chỉ fit trên phần train của từng fold."""
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from ..constants import SEED


def _vectorizers():
    return (
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )


def _classifier(name):
    if name == "lr":
        return LogisticRegression(C=4, class_weight="balanced", solver="liblinear", random_state=SEED)
    if name == "svm":
        return LinearSVC(C=0.5, class_weight="balanced", random_state=SEED, dual="auto")
    if name == "nb":
        return ComplementNB(alpha=0.3)
    raise ValueError(f"Mô hình không hỗ trợ: {name}")


def _score(clf):
    """Đưa đầu ra về [0, 1] để ngưỡng 0,5 và việc trộn xác suất dùng chung được."""
    if hasattr(clf, "predict_proba"):
        return lambda X: clf.predict_proba(X)[:, 1]
    return lambda X: expit(clf.decision_function(X))


def fit_predict(name, texts_tr, y_tr, *eval_sets):
    """Train 1 fold, trả về xác suất (n, 21) float32 cho từng tập trong eval_sets."""
    word, char = _vectorizers()
    X_tr = hstack([word.fit_transform(texts_tr), char.fit_transform(texts_tr)], format="csr")
    Xs = [hstack([word.transform(t), char.transform(t)], format="csr") for t in eval_sets]
    outs = [np.zeros((X.shape[0], y_tr.shape[1]), dtype=np.float32) for X in Xs]
    for j in range(y_tr.shape[1]):
        clf = _classifier(name).fit(X_tr, y_tr[:, j])
        for X, out in zip(Xs, outs):
            out[:, j] = _score(clf)(X)
    return outs[0] if len(outs) == 1 else outs
