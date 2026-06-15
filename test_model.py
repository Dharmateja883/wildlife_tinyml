import cv2
import joblib
import numpy as np

model = joblib.load("model/animal_model.pkl")

img = cv2.imread("dataset/bear/bear1.jpg", 0)

if img is None:
    print("Error: Image not found")
    exit()

# Resize image
img = cv2.resize(img, (32, 32))

# Convert image to NumPy array (optional clarity)
img = np.array(img)

#  Flatten using NumPy → 1024 features
feature = np.reshape(img, (1, -1))

# Prediction
prediction = model.predict(feature)

print("Animal detected:", prediction[0])