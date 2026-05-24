import tensorflow as tf

# Path to your trained model
h5_model_path = "model/currency_mobilenet_model.h5"

# Where to save TFLite model
tflite_model_path = "model/currency_model.tflite"

# Load the .h5 model
model = tf.keras.models.load_model(h5_model_path)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the .tflite file
with open(tflite_model_path, "wb") as f:
    f.write(tflite_model)

print("Conversion Successful! Saved as:", tflite_model_path)
