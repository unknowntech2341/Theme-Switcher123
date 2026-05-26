import numpy as np
import pandas as pd
import math
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=42)
model = KNeighborsClassifier(n_neighbors=5)

# =====================================================
# MULTI-CLASS EVALUATION
# =====================================================
def eval_multi(X, y, name):
    acc = []; p = []; r = []; g = []

    for tr, te in cv.split(X, y):
        model.fit(X[tr], y[tr])
        yp = model.predict(X[te])

        acc.append(accuracy_score(y[te], yp))
        pr = precision_score(y[te], yp, average='macro', zero_division=0)
        re = recall_score(y[te], yp, average='macro', zero_division=0)

        p.append(pr); r.append(re); g.append(math.sqrt(pr * re))

    print(f"\n{name}")
    print("Accuracy :", np.mean(acc))
    print("Precision:", np.mean(p))
    print("Recall   :", np.mean(r))
    print("G-Mean   :", np.mean(g))

# =====================================================
# BINARY EVALUATION
# =====================================================
def eval_binary(X, y, name):
    acc = []; p = []; r = []; g = []; auc = []

    for tr, te in cv.split(X, y):
        model.fit(X[tr], y[tr])
        yp = model.predict(X[te])
        yp_prob = model.predict_proba(X[te])[:,1]

        acc.append(accuracy_score(y[te], yp))
        pr = precision_score(y[te], yp, zero_division=0)
        re = recall_score(y[te], yp, zero_division=0)

        p.append(pr); r.append(re)
        g.append(math.sqrt(pr * re))
        auc.append(roc_auc_score(y[te], yp_prob))

    print(f"\n{name}")
    print("Accuracy :", np.mean(acc))
    print("Precision:", np.mean(p))
    print("Recall   :", np.mean(r))
    print("G-Mean   :", np.mean(g))
    print("AUC      :", np.mean(auc))

# =====================================================
# IRIS
# =====================================================
data = load_iris()
eval_multi(data.data, data.target, "IRIS DATASET")

# =====================================================
# FEMA (ONLINE BINARY)
# =====================================================
fema = pd.read_csv(
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    header=None
)
eval_binary(fema.iloc[:, :-1].values, fema.iloc[:, -1].values, "FEMA DATASET")

# =====================================================
# HABERMAN
# =====================================================
hab = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data",
    header=None
)
eval_binary(hab.iloc[:, :-1].values, hab.iloc[:, -1].values, "HABERMAN DATASET")

# =====================================================
# ECOLI
# =====================================================
eco = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data",
    sep='\s+', header=None
)
eval_multi(eco.iloc[:, 1:-1].values, eco.iloc[:, -1].values, "ECOLI DATASET")

# =====================================================
# GLASS
# =====================================================
glass = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data",
    header=None
)
eval_multi(glass.iloc[:, 1:-1].values, glass.iloc[:, -1].values, "GLASS DATASET")

# =====================================================
# KDD (ENCODE CATEGORICAL FEATURES)
# =====================================================
kdd = pd.read_csv(
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.csv"
)

for col in kdd.select_dtypes(include='object'):
    kdd[col] = LabelEncoder().fit_transform(kdd[col])

X = kdd.iloc[:, :-1].values
y = LabelEncoder().fit_transform(kdd.iloc[:, -1])

eval_binary(X, y, "KDD DATASET")

