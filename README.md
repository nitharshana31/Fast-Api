# Iris Flower Classification API

## Problem
Classify iris flowers into species (setosa, versicolor, virginica) based on 4 features.

## Dataset
- Built-in sklearn Iris dataset
- Saved as iris.csv for portability

## Model
- RandomForestClassifier
- Accuracy ~95%

## API Endpoints
- `GET /` → Health check
- `POST /predict` → Predict iris species
- `GET /model-info` → Model metadata

## Example Request
```json
POST /predict
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
