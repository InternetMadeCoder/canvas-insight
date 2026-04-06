import cv2
import os
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
import pickle

# --------- Gabor Feature Function ----------
def gabor_features(img):
    features = []
    for theta in np.arange(0, np.pi, np.pi / 4):
        kernel = cv2.getGaborKernel((9, 9), 4.0, theta, 10.0, 0.5)
        filtered = cv2.filter2D(img, cv2.CV_8UC3, kernel)
        features.append(filtered.mean())
        features.append(filtered.var())
    return features

# --------- Extract Features ----------
def extract_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (128, 128))

    # HOG
    hog_features = hog(resized,
                       orientations=9,
                       pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2),
                       feature_vector=True)

    # Gabor
    gabor_feat = gabor_features(resized)

    return np.hstack([hog_features, gabor_feat])

# --------- Load Dataset ----------
def load_dataset(dataset_path):
    X = []
    y = []

    classes = ["anime", "cartoon", "human"]

    for label, category in enumerate(classes):
        path = os.path.join(dataset_path, category)

        for file in os.listdir(path):
            img_path = os.path.join(path, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            features = extract_features(img)
            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)


# --------- MAIN ----------
dataset_path = "dataset"

print("Loading dataset...")
X, y = load_dataset(dataset_path)

print("Training model...")
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved!")