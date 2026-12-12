# Machine Learning Project Documentation

This project contains three supervised/unsupervised learning tasks and a GUI for running predictions:

- **Part A:** numerical regression of vehicle prices.
- **Part B:** fruit image classification.
- **Part C:** spam versus ham text classification.

## Getting the project running

### Requirements

- Python 3.10 or newer is recommended.
- Git, if you are cloning the repository.
- A virtual environment is recommended so the project dependencies stay separate from other Python installations.

### 1. Get the source and install dependencies

From a terminal, clone the repository and enter its directory (or open a terminal in the existing project directory):

```bash
git clone <repository-url>
cd ML-Models
```

Create and activate a virtual environment, then install the pinned dependencies:

```bash
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Then install the packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Launch the prediction GUI

Run this command from the repository root:

```bash
python -m streamlit run gui/app.py
```

Streamlit prints a local address in the terminal and normally opens it in your browser. Use the sidebar to switch among **Car Price Prediction**, **Fruit Classification**, and **Spam Detection**. Choose a model, enter the requested input (or upload an image), then submit the prediction.

The GUI loads model artifacts from `models/` when it starts. Those artifacts are included in this repository. Keep the directory structure intact and start the app from the project root so the model and helper-module paths resolve correctly. If startup reports a missing model file, confirm that the repository checkout includes the relevant files under `models/numerical/`, `models/images/`, and `models/text/`.

### 3. Run or retrain the notebooks (optional)

The analysis and training notebooks are in `part_a_numerical/`, `part_b_images/`, and `part_c_text/`. Start Jupyter from the project root with:

```bash
python -m jupyter lab
```

Part A and Part C data files are included under their respective `data/` folders. Part B notebook preprocessing expects the original Fruits-360 data at `dataset/fruits-360_original-size/new_data`; that dataset and the intermediate `processed_data/` and `extracted_features/` directories are not included. To rerun the full Part B pipeline, obtain the dataset, put it at the path expected by `part_b_images/02_preprocessing.ipynb`, and run notebooks 01 through 05 in order. The existing GUI can make image predictions with the committed image models without rerunning training.

For notebook paths that are relative to each notebook's directory, open and run the notebook in Jupyter with its project folder as the working directory, and check any path constants near the beginning of the notebook if your Jupyter server chooses a different working directory.

## 1. Dataset information

### Part A — vehicle prices

| Field | Details |
|---|---|
| Dataset name | **Car Prices Dataset** |
| Source link | **https://www.kaggle.com/datasets/sidharth178/car-prices-dataset** |
| Task / target | Regression; `Price` |
| Samples | 18,798 after filtering (19,237 before filtering) |
| Split | Train 13,158; validation 2,820; test 2,820 (70/15/15, random state 42) |
| Class labels | Not applicable |

Rows were filtered to prices between 100 and 200,000 and mileage at or below 1,000,000. The CSV in the repository is `part_a_numerical/data/train.csv`.

### Part B — fruit images

| Field | Details |
|---|---|
| Dataset name | **Fruits-360 dataset** |
| Source link | **https://www.kaggle.com/datasets/moltean/fruits** |
| Samples | 14,592 images inventoried; 14,591 unique images after duplicate removal |
| Classes | 4: apple, orange, Blackberry, Banana |
| Image dimensions | Source examples have varying dimensions (example: 399 × 447 × 3); resized to 64 × 64 × 3 |
| Split | Train 9,823; validation 2,184; test 2,584; total 14,591 in saved feature arrays |

The one-image difference between the inventory count and saved splits is present in the notebook outputs. Split selection is group-based, with groups assigned to train, validation, or test separately within each class. The split counts by class are below; counts are inferred from evaluation supports and training output where available:

| Class | Train | Validation | Test | Unique total after cleaning |
|---|---:|---:|---:|---:|
| apple | 7,954 | 1,408 | 1,665 | 11,027 |
| orange | 1,100 | 477 | 473 | 2,050 |
| Blackberry | 600 | 150 | 292 | 1,042 |
| Banana | 169 | 149 | 154 | 472 |
| **Total** | **9,823** | **2,184** | **2,584** | **14,591** |


### Part C — spam and ham text

| Field | Details |
|---|---|
| Dataset name | **Spam ham dataset** |
| Source link | **https://www.kaggle.com/datasets/bagavathypriya/spam-ham-dataset** |
| Samples | 5,069 in the modeling split outputs |
| Classes | 2: ham (label 0), spam (label 1) |
| Split | Train 3,548; validation 760; test 761 (70/15/15, stratified; random state 42) |
| Train class counts | Ham 3,136; spam 412 |
| Validation class counts | Ham 672; spam 88 |
| Test class counts | Ham 673; spam 88 |


## 2. Preprocessing and feature extraction

### Part A

The price notebook filters implausible price and mileage values, separates `Price` as the target, and processes the remaining numeric and categorical columns. The KNN pipeline imputes missing values, scales numeric variables, and one-hot encodes categorical values. The trained linear model reports 1,396 transformed coefficients, so its processed input dimension is 1,396. The exact feature names are generated by the preprocessing pipeline and are not documented as a stable list in the report.

### Part B

Images are read with OpenCV, converted BGR→RGB, resized to 64×64, and normalized to float32 in [0, 1]. Each image is represented by concatenated handcrafted features:

- **HOG:** grayscale image, 9 orientations, 8×8 pixels per cell, 2×2 cells per block, L2-Hys normalization; 1,764 values.
- **Color histogram:** normalized per-channel RGB histogram; 32 bins per channel, 96 values total.
- **Combined feature vector:** 1,860 dimensions per image (1,764 HOG + 96 color).

Standard scaling is used for Logistic Regression and K-Means variants. The selected KNN operates on unscaled combined feature values. Training data balancing variants are evaluated in the model-training notebook.

### Part C

Text is cleaned into `cleaned_text`, then represented with word-level TF-IDF using unigrams and bigrams (`ngram_range=(1, 2)`), `min_df=2`, and `sublinear_tf=True`. TF-IDF is fit on training text only and applied to validation/test text.

## 3. Models and hyperparameters

### Part A

| Model | Search / selection on validation | Final configuration |
|---|---|---|
| Linear Regression (`sklearn.linear_model.LinearRegression`) | Ordinary Least Squares has no regularization hyperparameters to tune. Evaluated `fit_intercept=True` (default) on the validation set: MAE 8,738.52, RMSE 13,375.47, R² 0.4535. | `fit_intercept=True`; learned intercept 27,969.01 and 1,396 feature coefficients. Saved as a preprocessing + regression pipeline at `models/numerical/linear-regression.joblib`. |
| KNN Regressor (`sklearn.neighbors.KNeighborsRegressor`) | Tuned `n_neighbors` over `{3, 5, 7, 9, 11, 15, 20, 25, 30, 40, 50, 60, 80, 100}` with `weights="distance"` and default Euclidean distance. Each candidate was scored on validation MAE; `k=9` was selected with validation MAE 5,601.01. | `n_neighbors=9`, `weights="distance"`, `metric="minkowski"` (`p=2`); final feature dimension 1,371. The notebook retrains on training plus validation data for test evaluation. GUI artifact: `models/numerical/knn.joblib`. |

Both models use a `ColumnTransformer` fitted on training data only. Numeric fields are median-imputed and standardized; categorical fields are most-frequent-imputed and one-hot encoded. The resulting Linear Regression representation has 1,396 features (7 numeric and 1,389 categorical indicators). The KNN pipeline's final representation has 1,371 features.

### Part B

Validation candidates and training variants are evaluated in `part_b_images/04_model_training.ipynb`. Selection uses validation macro-F1 and accuracy (macro-F1 is primary; accuracy breaks ties). The saved model evaluation is in `part_b_images/05_evaluation.ipynb`.

| Model | Search / selection | Final configuration evidenced by saved model / notebook |
|---|---|---|
| Logistic Regression | Tested C values and original/balanced training variants; selected on validation macro-F1, then accuracy. | `C=10`; scaled original training variant |
| KNN Classifier | Compared candidate neighbor counts/training variants on validation. | Saved KNN classifier; `n_neighbors` value is not printed in the available output; no scaler required |
| K-Means | Tested cluster counts and feature/training variants; validation macro-F1 and accuracy used for selection. | `n_clusters=20`, `init="k-means++"`, `n_init=10`, `max_iter=300`, `random_state=42`; scaled original features |

### Part C

The validation criterion is spam-class F1. Final model fitting in the notebook omits `class_weight` even though Logistic Regression candidates were tested with balanced class weights.

| Model | Candidate hyperparameters | Validation selection | Final configuration |
|---|---|---|---|
| Logistic Regression | `C ∈ {100, 300, 1000, 3000, 10000, 30000}`; candidate runs used `class_weight="balanced"`, `max_iter=10000`, `random_state=42`. | Highest validation spam F1; reported tie at C=10,000 and 30,000, first maximum selected. | `C=10000`, `max_iter=10000`, `random_state=42`; default class weighting in final fit |
| Linear SVM | `C ∈ {0.01, 0.1, 1, 10, 100}`; `max_iter=10000`, `random_state=42`. | Highest validation spam F1. | `LinearSVC(C=1, max_iter=10000, random_state=42)` |

Both use the same training-only TF-IDF representation.

## 4. Test-set results

### Part A — regression

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 8,749.75 | 13,488.51 | 0.3904 |
| KNN Regressor | 5,337.41 | 9,194.28 | 0.6138 |

**Predicted vs Actual plots:**

- Linear Regression: ![Linear Regression predicted vs actual](assets/numerical/linear-regression/predicted-VS-actual.png)
- KNN: ![KNN predicted vs actual](assets/numerical/knn/predicted-Vs-actual.png)

### Part B — image classification

Overall test accuracy: Logistic Regression **96.44%**, KNN **90%**, K-Means **93%**. The detailed per-class results are below (precision, recall, F1, support). Confusion matrices are row=true class and column=predicted class; see linked images.

#### Logistic Regression

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 0.99 | 0.98 | 0.98 | 1,665 |
| orange | 0.94 | 1.00 | 0.97 | 473 |
| Blackberry | 0.94 | 0.86 | 0.90 | 292 |
| Banana | 0.83 | 0.94 | 0.88 | 154 |

![Logistic Regression image confusion matrix](assets/image/logistic-regression/logistic_regression_confusion_matrix.png)

#### KNN

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 0.91 | 0.96 | 0.93 | 1,665 |
| orange | 0.84 | 1.00 | 0.92 | 473 |
| Blackberry | 0.96 | 0.45 | 0.61 | 292 |
| Banana | 0.96 | 0.88 | 0.92 | 154 |

![KNN image confusion matrix](assets/image/knn/knn_confusion_matrix.png)

#### K-Means (clusters mapped to classes)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple | 0.91 | 1.00 | 0.95 | 1,665 |
| orange | 0.99 | 1.00 | 1.00 | 473 |
| Blackberry | 0.95 | 0.61 | 0.74 | 292 |
| Banana | 1.00 | 0.64 | 0.78 | 154 |

Test silhouette score: **0.0402** (17 active clusters). Cluster-to-label mapping learned from training data:

| Cluster | Label | Cluster | Label |
|---:|---|---:|---|
| 0–7 | apple | 8 | Blackberry |
| 9 | Banana | 10–12 | apple |
| 13 | orange | 14–16 | apple |
| 17 | orange | 18 | Banana |
| 19 | orange | | |

![K-Means image confusion matrix](assets/image/kmeans/kmeans_confusion_matrix.png)

### Part C — text classification

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Logistic Regression | ham | 0.99 | 1.00 | 0.99 | 673 |
| Logistic Regression | spam | 0.98 | 0.91 | 0.94 | 88 |
| Linear SVM | ham | 0.99 | 1.00 | 0.99 | 673 |
| Linear SVM | spam | 1.00 | 0.89 | 0.94 | 88 |

Test accuracy is **0.9869** for both Logistic Regression and Linear SVM (rounded to 0.99 in the classification reports). From the saved predictions, the confusion matrices in ham/spam order are Logistic Regression `[[671, 2], [8, 80]]` and Linear SVM `[[673, 0], [10, 78]]` (rows are actual; columns are predicted).

![text classification confusion matrix](assets/text/confusion_matrix.png)

## 5. Comparison and discussion

### Part A

KNN performs better on the held-out test set: its MAE is about 39.0% lower, RMSE about 31.8% lower, and R² is higher by 0.2234. This indicates that local similarity in the processed vehicle feature space captures price patterns better than a single linear relationship. Both models still have substantial error, and RMSE being higher than MAE indicates some larger residuals. The plots show the distribution of under- and over-predictions.

### Part B

Logistic Regression is the strongest overall image classifier, with the highest test accuracy and a strong balance of class recall. KNN performs especially poorly on Blackberry (45% recall), indicating many Blackberry images are assigned to another class; orange recall is perfect. K-Means reaches 93% accuracy, but its low silhouette score (0.0402) signals weakly separated clusters, and Blackberry and Banana recall (61% and 64%) remain below apple/orange. The dominant dataset imbalance (1,665 apple test examples versus 154 Banana) means accuracy alone overstates performance on smaller classes; macro-F1 and per-class recall are useful complements.

### Part C

Both text models achieve 98.69% accuracy. Logistic Regression identifies spam with 90.91% recall versus 88.64% for Linear SVM, while SVM's spam precision is 1.00 versus 0.9756 for Logistic Regression. Their ham scores are almost identical. The primary observed error pattern is missed spam (false negatives), especially for SVM: Logistic Regression misses 8 of 88 spam messages and Linear SVM misses 10.

## 6. GUI prediction screenshots

### Numerical / Part A tab

![GUI Part A prediction screenshot](assets/gui/image_01.png)

![GUI Part A prediction screenshot](assets/gui/image_02.png)

### Image / Part B tab

![GUI Part A prediction screenshot](assets/gui/image_03.png)

![GUI Part A prediction screenshot](assets/gui/image_04.png)

![GUI Part A prediction screenshot](assets/gui/image_05.png)

### Text / Part C tab

![GUI Part A prediction screenshot](assets/gui/image_06.png)

![GUI Part A prediction screenshot](assets/gui/image_07.png)

## 7. Team contributions

| Team member | Contribution |
|---|---|
| **Mazen Mohamed** | **numerical prediction** |
| **Mazen Mostafa** | **numerical prediction** |
| **Youssef Ahmed** | **image classification** |
| **Youssef Bahaa** | **image classification** |
| **Loayy Waheed** | **text classification** |
| **Mohamed Bassam** | **graphical user interface** |
