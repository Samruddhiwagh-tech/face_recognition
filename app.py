'''image_recognization/
│
├── dataset/          # FOLDER: Keep it empty for now. Captured images will go here automatically.
│   └── (subfolders created per person automatically when capturing faces)
│
├── trainer.yml       # FILE: Will be created automatically after running train_model.py
├── labels.pkl        # FILE: Will be created automatically after running train_model.py
├── app.py            # FILE: This is your main Flask web app (paste code I gave for app.py)
├── capture_faces.py  # FILE: Script to capture images of each person
├── train_model.py    # FILE: Script to train LBPH model using captured images
├── static/           # FOLDER: For CSS, JS, images
│   └── style.css     # Optional: your custom CSS if you want to style the web page
└── templates/        # FOLDER: For HTML pages
    └── index.html    # FILE: Paste the HTML code I gave for index.html'''
from flask import Flask, render_template, Response
import cv2
import pickle

app = Flask(__name__)

# Load face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# Load label dictionary
with open("labels.pkl", "rb") as f:
    labels = pickle.load(f)

# Initialize Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Initialize webcam
cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            id_, conf = recognizer.predict(roi_gray)

            # Lower conf = better match
            if conf < 60:  # Adjust threshold if needed
                name = labels[id_]
                color = (0, 255, 0)  # Green for recognized
            else:
                name = "Unknown"
                color = (0, 0, 255)  # Red for unknown

            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)

