# Plant Disease Detector

An AI tool that identifies plant diseases from a photo of a leaf.
Built with Python, TensorFlow (MobileNetV2), and Flask.


## Why this project
Crop diseases cause big losses for farmers. Early detection helps
farmers act quickly. This project is a first step toward a low-cost
tool that works from a phone or a Raspberry Pi.

## Results
- Dataset: PlantVillage (38 classes)
- Validation accuracy: 98.5%

## How to run
1. Clone the repo and create a virtual environment
2. pip install -r requirements.txt
3. Download PlantVillage and put the class folders in data/
4. python train.py
5. python app.py and open http://127.0.0.1:5000

## Limitations
Trained on clean lab photos, so accuracy drops on real field photos.

## Next steps
- Add real field photos to the training data
- Run on a Raspberry Pi with a camera
- Add Hindi and Urdu results for farmers