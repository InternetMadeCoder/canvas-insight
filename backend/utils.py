import cv2
import numpy as np
from skimage.feature import hog

def gabor_features(img):
    features = []
    for theta in np.arange(0, np.pi, np.pi / 4):
        kernel = cv2.getGaborKernel((9, 9), 4.0, theta, 10.0, 0.5)
        filtered = cv2.filter2D(img, cv2.CV_8UC3, kernel)
        features.append(filtered.mean())
        features.append(filtered.var())
    return features

def extract_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (128, 128))

    hog_features = hog(resized,
                       orientations=9,
                       pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2),
                       feature_vector=True)

    gabor_feat = gabor_features(resized)

    return np.hstack([hog_features, gabor_feat])