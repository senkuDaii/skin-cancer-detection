import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load trained CNN model
model = tf.keras.models.load_model("skin_cancer_cnn.h5")

# Define label mapping
label_map = {0: "Benign", 1: "Malignant"}

# Ensure uploads directory exists
os.makedirs("uploads", exist_ok=True)

# Image preprocessing function
def preprocess_image(image_path):
    img = load_img(image_path, target_size=(224, 224))  # Resize image to match model input
    img_array = img_to_array(img) / 255.0  # Normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # Expand dimensions for model
    return img_array

# Serve the frontend (index.html)
@app.route("/")
def home():
    return render_template("index.html")

# API endpoint to predict image class
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    file_path = os.path.join("uploads", file.filename)
    file.save(file_path)

    # Preprocess and predict
    img_array = preprocess_image(file_path)
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return jsonify({"class": label_map[class_idx], "confidence": confidence})

# Run Flask app
if __name__ == "__main__":
    app.run(debug=True)