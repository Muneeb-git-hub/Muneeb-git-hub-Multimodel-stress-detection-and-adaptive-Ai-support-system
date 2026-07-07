# test_model_load.py
# run this on your PC
import tensorflow as tf
import os

# try loading as keras model
model_path = 'models/resnet_savedmodel'

try:
    model = tf.keras.models.load_model(model_path)
    print("Keras load: OK")
    print(f"Layers: {len(model.layers)}")
    # print last 5 layer names
    for layer in model.layers[-5:]:
        print(f"  {layer.name}")
except Exception as e:
    print(f"Keras load failed: {e}")

# try saved model load
try:
    model = tf.saved_model.load(model_path)
    print("\nSavedModel load: OK")
except Exception as e:
    print(f"SavedModel load failed: {e}")