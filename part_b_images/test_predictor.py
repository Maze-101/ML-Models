from image_predictor import predict_image

image_path = r""

for model_name in ["logistic_regression", "knn", "kmeans"]:
    result = predict_image(image_path, model_name)

    print(result)