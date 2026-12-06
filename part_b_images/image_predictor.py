import time
import joblib
import cv2
import numpy as np
from pathlib import Path
from skimage.feature import hog


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_PATH = BASE_DIR / "models" / "images"

IMG_SIZE = 64
HIST_BINS = 32

CLASSES = ["apple", "orange", "Blackberry", "Banana"]


def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image = image.astype(np.float32) / 255.0

    return image


def extract_hog_features(image):

    gray_image = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    features = hog(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )

    return np.asarray(features, dtype=np.float32)


def extract_color_features(image):

    features = []

    for channel in range(3):

        histogram, _ = np.histogram(
            image[:, :, channel],
            bins=HIST_BINS,
            range=(0, 1)
        )

        histogram = histogram.astype(np.float32)

        histogram = histogram / histogram.sum()

        features.extend(histogram)

    return np.array(features, dtype=np.float32)


def extract_features(image):

    hog_features = extract_hog_features(image)

    color_features = extract_color_features(image)

    return np.concatenate([
        hog_features,
        color_features
    ])
    
    
MODELS = {
    "logistic_regression": {
        "model": joblib.load(
            MODELS_PATH / "logistic_regression.pkl"
        ),
        "scaler": joblib.load(
            MODELS_PATH / "logistic_regression_scaler.pkl"
        )
    },

    "knn": {
        "model": joblib.load(
            MODELS_PATH / "knn.pkl"
        ),
        "scaler": joblib.load(
            MODELS_PATH / "knn_scaler.pkl"
        )
    },

    "kmeans": {
        "model": joblib.load(
            MODELS_PATH / "kmeans.pkl"
        ),
        "scaler": joblib.load(
            MODELS_PATH / "kmeans_scaler.pkl"
        ),
        "mapping": joblib.load(
            MODELS_PATH / "kmeans_mapping.pkl"
        )
    }
}
    
    
def predict_image(
    image_path,
    model_name="logistic_regression"
):

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")

    start_time = time.perf_counter()

    # Preprocessing
    image = preprocess_image(image_path)

    # Feature extraction
    features = extract_features(image)

    features = features.reshape(1, -1)

    # Select model
    model_data = MODELS[model_name]

    model = model_data["model"]
    scaler = model_data["scaler"]

    # Apply scaling if required
    if scaler is not None:
        features = scaler.transform(features)

    # Prediction
    prediction = int(model.predict(features)[0])

    # Convert cluster ID to class label
    if model_name == "kmeans":
        prediction = model_data["mapping"][prediction]

    predicted_class = CLASSES[prediction]

    prediction_time = time.perf_counter() - start_time

    return {
        "class": predicted_class,
        "model": model_name,
        "prediction_time": prediction_time
    }   
    
    
if __name__ == "__main__":
    print("All models loaded successfully!")
    print("Available models:")

    for model_name in MODELS:
        print("-", model_name)