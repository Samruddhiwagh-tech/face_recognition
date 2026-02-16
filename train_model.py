import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

dataset_path = "dataset"
faces = []
labels = []
label_map = {}  # Map numeric label → name
current_label = 0

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue

    label_map[current_label] = person_name
    for image_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, image_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        faces.append(img)
        labels.append(current_label)
    current_label += 1

recognizer.train(faces, np.array(labels))
recognizer.write("trainer.yml")

# Save label map
import pickle
with open("labels.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("Model trained successfully!")
