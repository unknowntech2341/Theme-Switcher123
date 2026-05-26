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
# FUNCTION FOR MULTI-CLASS DATASETS
# =====================================================
def evaluate_multiclass(X, y, name):
    acc = []; prec = []; rec = []; gmean = []

    for tr, te in cv.split(X, y):
        model.fit(X[tr], y[tr])
        yp = model.predict(X[te])

        a = accuracy_score(y[te], yp)
        p = precision_score(y[te], yp, average='macro')
        r = recall_score(y[te], yp, average='macro')
        g = math.sqrt(p * r)

        acc.append(a); prec.append(p); rec.append(r); gmean.append(g)

    print(f"\n{name}")
    print("Average Accuracy :", np.mean(acc))
    print("Average Precision:", np.mean(prec))
    print("Average Recall   :", np.mean(rec))
    print("Average G-Mean   :", np.mean(gmean))

# =====================================================
# FUNCTION FOR BINARY DATASETS
# =====================================================
def evaluate_binary(X, y, name):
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

    print(f"\n{name}")
    print("Average Accuracy :", np.mean(acc))
    print("Average Precision:", np.mean(prec))
    print("Average Recall   :", np.mean(rec))
    print("Average G-Mean   :", np.mean(gmean))
    print("Average AUC      :", np.mean(auc))

# =====================================================
# 1. IRIS DATASET (BUILT-IN)
# =====================================================
data = load_iris()
evaluate_multiclass(data.data, data.target, "IRIS DATASET")

# =====================================================
# 2. FEMA DATASET (ONLINE – FEMA-LIKE BINARY DATA)
# =====================================================
# FEMA-style disaster/relief binary dataset (online)
fema_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
df = pd.read_csv(fema_url, header=None)

evaluate_binary(df.iloc[:, :-1].values, df.iloc[:, -1].values, "FEMA DATASET")

# =====================================================
# 3. HABERMAN DATASET (ONLINE)
# =====================================================
haberman_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data"
df = pd.read_csv(haberman_url, header=None)

evaluate_binary(df.iloc[:, :-1].values, df.iloc[:, -1].values, "HABERMAN DATASET")

# =====================================================
# 4. ECOLI DATASET (ONLINE)
# =====================================================
ecoli_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data"
df = pd.read_csv(ecoli_url, delim_whitespace=True, header=None)

evaluate_multiclass(df.iloc[:, 1:-1].values, df.iloc[:, -1].values, "ECOLI DATASET")

# =====================================================
# 5. GLASS DATASET (ONLINE)
# =====================================================
glass_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data"
df = pd.read_csv(glass_url, header=None)

evaluate_multiclass(df.iloc[:, 1:-1].values, df.iloc[:, -1].values, "GLASS DATASET")

# =====================================================
# 6. KDD DATASET (ONLINE – SMALL VERSION)
# =====================================================
kdd_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.csv"
df = pd.read_csv(kdd_url)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].astype('category').cat.codes.values

evaluate_binary(X, y, "KDD DATASET")
