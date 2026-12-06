from image_predictor import predict_image

image_path = r"C:\Users\yz\Documents\GitHub\machine-learing-project\part_b_images\dataset\fruits-360_original-size\new_data\orange\Orange 5__449.jpg"

for model_name in ["logistic_regression", "knn", "kmeans"]:
    result = predict_image(image_path, model_name)

    print(result)