# Part B – Fruit Image Classification

## Overview

This part of the project classifies fruit images into four categories:

- Apple
- Orange
- Blackberry
- Banana

## Available Models

- Logistic Regression (Recommended)
- K-Nearest Neighbors (KNN)
- K-Means Clustering

## Required Files for GUI Integration

```text
part_b_images/
├── models/
│   ├── logistic_regression.pkl
│   ├── logistic_regression_scaler.pkl
│   ├── knn.pkl
│   ├── knn_scaler.pkl
│   ├── kmeans.pkl
│   ├── kmeans_scaler.pkl
│   ├── kmeans_mapping.pkl
│   └── classes.npy
├── image_predictor.py
└── test_predictor.py
```

## Installation

Python 3.12 is recommended.

Install the required libraries from the project root:

```bash
pip install -r requirements.txt
```

## GUI Integration

Use `image_predictor.py` to integrate the trained models into the GUI.

The prediction process includes:

1. Image resizing (64 × 64).
2. Image normalization.
3. HOG and Color Histogram feature extraction.
4. Feature scaling when required.
5. Model prediction.
6. Returning the predicted fruit class.

The GUI should allow the user to upload an image and display the predicted fruit class.

Logistic Regression is recommended as the default model.

## Testing

Use `test_predictor.py` to test the prediction functionality before integrating it into the GUI.

## Dataset and Notebooks

The dataset, processed data, and extracted features are not required for GUI integration.

They are excluded from GitHub due to their size and will be shared separately for anyone who needs to run the notebooks or retrain the models.

## Important Notes

- Do not modify the saved models, scalers, or class mapping.
- Keep the original folder structure.
- Retraining the models is not required for GUI integration.
- For best results, use images containing a single fruit with a plain background.
