

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


data = load_iris()
X = data.data
y = data.target


cv = RepeatedStratifiedKFold(
    n_splits=4,
    n_repeats=5,
    random_state=42
)


k_values = [1, 3, 5, 7, 9, 11]

print("KNN Hyper-parameter Tuning using 5×4 Cross Validation\n")

best_k = None
best_accuracy = 0


for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    acc = []

    for train, test in cv.split(X, y):
        model.fit(X[train], y[train])
        acc.append(model.score(X[test], y[test]))

    avg_acc = np.mean(acc)
    print(f"k = {k}  -->  Average Accuracy = {avg_acc:.4f}")

    if avg_acc > best_accuracy:
        best_accuracy = avg_acc
        best_k = k


print("\nBest value of k =", best_k)
print("Maximum Average Accuracy =", best_accuracy)
