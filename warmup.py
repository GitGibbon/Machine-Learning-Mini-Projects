from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
import numpy

scaler = StandardScaler()
model = LogisticRegression()
cancer = load_breast_cancer()

X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 90, stratify=y)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model.fit(X_train_scaled, y_train)
testing = model.score(X_test_scaled, y_test)
predictions = model.predict(X_test_scaled)
x = model.predict_proba(X_test_scaled)

for i in range(len(predictions)):
    if (y_test[i] != predictions[i]):
        if y_test[i] == 0:
            print(f"Critical Error on prediction {i}: Malignant")
            print(f"Model Confidence: {x[i][1]:.2f}")
        else:
            print(f"Oversight on prediction {i}: Benign")
            print(f"Model Confidence: {x[i][0]:.2f}")
print(confusion_matrix(y_test, predictions, labels = [0, 1]))
print(classification_report(y_test, predictions, target_names=cancer.target_names))

tree = DecisionTreeClassifier(random_state=0)
tree.fit(X_train_scaled, y_train)
print(tree.score(X_test_scaled, y_test))
predictions_unseen = tree.predict(X_test_scaled)
predictions_seen = tree.predict(X_train_scaled)
##This is an example of overfitting and how certain model choices can create false narratives.
print(classification_report(y_train, predictions_seen, target_names=cancer.target_names))
print(classification_report(y_test, predictions_unseen, target_names=cancer.target_names))
