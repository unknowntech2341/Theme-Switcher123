import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import math

# Load Iris
data = load_iris()
X = data.data
y = data.target

cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=42)

model = KNeighborsClassifier(n_neighbors=5)

acc = []; prec = []; rec = []; gmean = []

for tr, te in cv.split(X, y):
    model.fit(X[tr], y[tr])
    yp = model.predict(X[te])

    a = accuracy_score(y[te], yp)
    p = precision_score(y[te], yp, average='macro')
    r = recall_score(y[te], yp, average='macro')
    g = math.sqrt(p * r)

    acc.append(a)
    prec.append(p)
    rec.append(r)
    gmean.append(g)
    

print("Average Accuracy:", np.mean(acc))
print("Average Precision:", np.mean(prec))
print("Average Recall:", np.mean(rec))
print("Average G-Mean:", np.mean(gmean))


