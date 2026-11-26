import json
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, request, render_template_string

IMG_SIZE = (128, 128)

app = Flask(__name__)
model = tf.keras.models.load_model("model/plant_model.keras")
with open("model/class_names.json") as f:
    class_names = json.load(f)

PAGE = """
<!doctype html>
<title>Plant Disease Detector</title>
<body style="font-family: Arial; max-width: 500px; margin: 40px auto;">
  <h1>Plant Disease Detector</h1>
  <p>Upload a photo of a single leaf.</p>
  <form method="post" enctype="multipart/form-data">
    <input type="file" name="photo" accept="image/*" required>
    <button type="submit">Check</button>
  </form>
  {% if result %}
    <h2>Result: {{ result }}</h2>
    <p>Confidence: {{ confidence }}%</p>
  {% endif %}
</body>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = confidence = None
    if request.method == "POST":
        img = Image.open(request.files["photo"]).convert("RGB").resize(IMG_SIZE)
        arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)
        probs = model.predict(arr)[0]
        i = int(np.argmax(probs))
        result = class_names[i].replace("___", " - ").replace("_", " ")
        confidence = round(float(probs[i]) * 100, 1)
    return render_template_string(PAGE, result=result, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)