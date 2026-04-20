from fastapi import FastAPI
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
import numpy as np

app = FastAPI()
iris = load_iris()
clf = DecisionTreeClassifier(random_state=42)
clf.fit(iris.data, iris.target)
class_names = ["setosa", "versicolor", "virginica"]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/predict")
def predict(sl: float, sw: float, pl: float, pw: float):
    pred = int(clf.predict([[sl, sw, pl, pw]])[0])
    return {"prediction": pred, "class_name": class_names[pred]}
