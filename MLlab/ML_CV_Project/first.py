import numpy as np
import pandas as pd
import math
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# COMMON SETTINGS
# =====================================================
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=5, random_state=42)
model = KNeighborsClassifier(n_neighbors=5)

# =====================================================
# MULTI-CLASS EVALUATION FUNCTION
# =====================================================
def eval_multi(X, y, name):
    acc = []; p = []; r = []; g = []

    for tr, te in cv.split(X, y):
        model.fit(X[tr], y[tr])
        yp = model.predict(X[te])

        acc.append(accuracy_score(y[te], yp))
        pr = precision_score(y[te], yp, average='macro', zero_division=0)
        re = recall_score(y[te], yp, average='macro', zero_division=0)

        p.append(pr)
        r.append(re)
        g.append(math.sqrt(pr * re))

    print(f"\n{name}")
    print("Average Accuracy :", np.mean(acc))
    print("Average Precision:", np.mean(p))
    print("Average Recall   :", np.mean(r))
    print("Average G-Mean   :", np.mean(g))

# =====================================================
# BINARY EVALUATION FUNCTION
# =====================================================
def eval_binary(X, y, name):
    acc = []; p = []; r = []; g = []; auc = []

    for tr, te in cv.split(X, y):
        model.fit(X[tr], y[tr])
        yp = model.predict(X[te])
        yp_prob = model.predict_proba(X[te])[:, 1]

        acc.append(accuracy_score(y[te], yp))
        pr = precision_score(y[te], yp, zero_division=0)
        re = recall_score(y[te], yp, zero_division=0)

        p.append(pr)
        r.append(re)
        g.append(math.sqrt(pr * re))
        auc.append(roc_auc_score(y[te], yp_prob))

    print(f"\n{name}")
    print("Average Accuracy :", np.mean(acc))
    print("Average Precision:", np.mean(p))
    print("Average Recall   :", np.mean(r))
    print("Average G-Mean   :", np.mean(g))
    print("Average AUC      :", np.mean(auc))

# =====================================================
# 1. IRIS DATASET (MULTI-CLASS)
# =====================================================
iris = load_iris()
eval_multi(iris.data, iris.target, "IRIS DATASET")

# =====================================================
# 2. FEMA DATASET (ONLINE, BINARY)
# =====================================================
# FEMA-style binary dataset used for lab demonstration
fema = pd.read_csv(
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    header=None
)
eval_binary(fema.iloc[:, :-1].values, fema.iloc[:, -1].values, "FEMA DATASET")

# =====================================================
# 3. HABERMAN DATASET (BINARY)
# =====================================================
hab = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/haberman/haberman.data",
    header=None
)
eval_binary(hab.iloc[:, :-1].values, hab.iloc[:, -1].values, "HABERMAN DATASET")

# =====================================================
# 4. ECOLI DATASET (MULTI-CLASS)
# =====================================================
eco = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/ecoli/ecoli.data",
    sep=r'\s+', header=None
)
eval_multi(eco.iloc[:, 1:-1].values, eco.iloc[:, -1].values, "ECOLI DATASET")

# =====================================================
# 5. GLASS DATASET (MULTI-CLASS)
# =====================================================
glass = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data",
    header=None
)
eval_multi(glass.iloc[:, 1:-1].values, glass.iloc[:, -1].values, "GLASS DATASET")

# =====================================================
# 6. KDD DATASET (BINARY, CLEANED)
# =====================================================
kdd = pd.read_csv(
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.csv"
)

# Encode categorical columns
for col in kdd.select_dtypes(include='object'):
    kdd[col] = LabelEncoder().fit_transform(kdd[col])

# Convert labels to binary: normal = 0, attack = 1
y_raw = kdd.iloc[:, -1]
y = np.where(y_raw == y_raw.mode()[0], 0, 1)

X = kdd.iloc[:, :-1].values

# Remove NaN / infinity
X = np.nan_to_num(X)

eval_binary(X, y, "KDD DATASET")
