from flask import Flask, request, jsonify
import pickle
import cv2
import numpy as np
from utils import extract_features
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

labels = ["anime", "cartoon", "human"]

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    # Read image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Extract features
    features = extract_features(img)

    # Predict
    pred = model.predict([features])[0]

    return jsonify({"prediction": labels[pred]})

if __name__ == "__main__":
    app.run(debug=True)