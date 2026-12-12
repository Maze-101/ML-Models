import sys
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="ML Models"
)


st.sidebar.title("ML Models")

page = st.sidebar.radio(
    "Choose your model",
    [
        "Car Price Prediction", 
        "Fruit Classification",
        "Spam Detection"
    ]
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

@st.cache_resource
def load_models():
    models = {
        "car_knn": joblib.load(ROOT/"models/numerical/knn.joblib"),
        "car_lr": joblib.load(ROOT/"models/numerical/linear-regression.joblib"),

        "vectorizer": joblib.load(ROOT /"models/text/tfidf_vectorizer.pkl"),
        "text_lr": joblib.load(ROOT /"models/text/logistic_regression.pkl"),
        "text_svm": joblib.load(ROOT /"models/text/linear_svm.pkl")
    }

    return models

models = load_models()


if page == "Car Price Prediction":
    st.title("Car Price Prediction")
    st.write("Enter information below:")

    with st.form("Car form"):
        col1, col2 = st.columns(2)
        with col1:
            levy = st.number_input("Levy", min_value=0.0, value=700.0)
            manufacturer = st.text_input("Manufacturer", "TOYOTA")
            car_model = st.text_input("Model", "Prius")
            year = st.number_input("Production Year", 1950, 2026, 2020)
            category = st.text_input("Category", "Sedan")
            leather = st.selectbox("Leather interior", ["Yes", "No"])
            fuel = st.text_input("Fuel Type", "Hybrid")
            engine_volume = st.number_input("Engine Volume L", min_value=0.1, value=1.8)
        with col2:
            mileage = st.number_input("Mileage", min_value=0.0, value=120000.0)
            cylinders = st.number_input("Cylinders", min_value=1, value=4)
            gearbox = st.text_input("Gear Type", "Automatic")
            drive_wheels = st.text_input("Drive Wheels", "Front")
            doors = st.text_input("Doors", "04-May")
            wheel = st.text_input("Wheel", "Left wheel")
            color = st.text_input("Color", "White")
            air_bags = st.number_input("Air Bags", min_value=0, value=8)
            turbo = st.checkbox("Turbo engine")

        model_choice = st.selectbox(
            "Choose prediction model",
            ["KNN", "Linear Regression"]
        )

        submitted = st.form_submit_button("Predict Price")

        if submitted:
            car_data = {
                "Levy": levy,
                "Manufacturer": manufacturer,
                "Model": car_model,
                "Prod. year": year,
                "Category": category,
                "Leather interior": leather,
                "Fuel type": fuel,
                "Engine volume": engine_volume,
                "Mileage": mileage,
                "Cylinders": cylinders,
                "Gear box type": gearbox,
                "Drive wheels": drive_wheels,
                "Doors": doors,
                "Wheel": wheel,
                "Color": color,
                "Airbags": air_bags,
            }
            car_df = pd.DataFrame([car_data])
            if model_choice == "KNN":
                prediction = models["car_knn"].predict(car_df)
            else:
                car_data["is_turbo"] = turbo
                car_df = pd.DataFrame([car_data])
                prediction = models["car_lr"].predict(car_df)

            st.success(f"Predicted Price: {prediction[0]:,.2f}")

elif page == "Fruit Classification":
    st.title("Fruit Classification")
    st.write("Upload a fruit image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    selected_model = st.selectbox(
        "Choose a model", 
        ["Logistic Regression", "KNN", "KMeans"]
    )

    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded image", width=300)
        if st.button("Predict Fruit"):
            from part_b_images.image_predictor import predict_image
            model_names = {
                "Logistic Regression": "logistic_regression",
                "KNN": "knn",
                "KMeans": "kmeans"
            }

            with tempfile.NamedTemporaryFile(suffix=Path(uploaded_file.name).suffix) as temp:
                temp.write(uploaded_file.getvalue())
                temp.flush()

                result = predict_image(temp.name, model_name=model_names[selected_model])

                st.success(f"Predict fruit: {result['class']}")
                st.caption(f"Prediction time: {result['prediction_time']:.4f} seconds")
elif page == "Spam Detection":
    st.title("Spam Detection")
    st.write("Enter a message to check if it is a spam or ham")

    message = st.text_area("Your message", height=175)

    selected_model = st.selectbox(
        "Choose a model",
        ["Logistic Regression", "Linear SVM"]
    )

    if st.button("Check Message"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            from part_c_text.utils.text_cleaning import clean_text

            cleaned_message = clean_text(message)
            transformed = models["vectorizer"].transform([cleaned_message])

            if selected_model == "Logistic Regression":
                prediction = models["text_lr"].predict(transformed)[0]
            else:
                prediction = models["text_svm"].predict(transformed)[0]

            if prediction == 1:
                st.error("This is SPAM!!!")
            else:
                st.success("This is HAM")


