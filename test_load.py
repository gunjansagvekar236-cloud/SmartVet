from model import FurVisionModel
import os

model_path = 'models/furvision_model.h5'
print(f"Checking if {model_path} exists: {os.path.exists(model_path)}")

fm = FurVisionModel()
if fm.load_model(model_path):
    print("SUCCESS! Model loaded independently of Keras version config errors.")
    fm.model.summary()
else:
    print("STILL FAILED.")
