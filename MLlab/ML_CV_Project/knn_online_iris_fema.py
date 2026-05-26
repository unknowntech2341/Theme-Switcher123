import numpy as np
import pandas as pd
import math
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

# =====================================================
# COMMON SETTINGS
# =====================================================
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=42)
model = KNeighborsClassifier(n_neighbors=5)

# =====================================================
# PART 1: IRIS DATASET (BUILT-IN, ONLINE NOT NEEDED)
# =====================================================
print("\n===== IRIS DATASET =====")

data = load_iris()
X = data.data
y = data.target

acc = []; prec = []; rec = []; gmean = []

for tr, te in cv.split(X, y):
    model.fit(X[tr], y[tr])
    yp = model.predict(X[te])

    a = accuracy_score(y[te], yp)
    p = precision_score(y[te], yp, average='macro')
    r = recall_score(y[te], yp, average='macro')
    g = math.sqrt(p * r)

    acc.append(a); prec.append(p); rec.append(r); gmean.append(g)

print("Average Accuracy :", np.mean(acc))
print("Average Precision:", np.mean(prec))
print("Average Recall   :", np.mean(rec))
print("Average G-Mean   :", np.mean(gmean))

# =====================================================
# PART 2: FEMA DATASET (ONLINE CSV)
# =====================================================
print("\n===== FEMA DATASET =====")

# Example FEMA-like binary dataset (online CSV)
# You can replace URL with any FEMA binary dataset URL
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

# Load online data
df = pd.read_csv(url, header=None)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values   # binary class

acc = []; prec = []; rec = []; gmean = []; auc = []

for tr, te in cv.split(X, y):
    model.fit(X[tr], y[tr])
    yp = model.predict(X[te])
    yp_prob = model.predict_proba(X[te])[:, 1]

    a = accuracy_score(y[te], yp)
    p = precision_score(y[te], yp)
    r = recall_score(y[te], yp)
    g = math.sqrt(p * r)
    au = roc_auc_score(y[te], yp_prob)

    acc.append(a); prec.append(p); rec.append(r); gmean.append(g); auc.append(au)

print("Average Accuracy :", np.mean(acc))
print("Average Precision:", np.mean(prec))
print("Average Recall   :", np.mean(rec))
print("Average G-Mean   :", np.mean(gmean))
print("Average AUC      :", np.mean(auc))
