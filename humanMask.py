import os
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# --- CONFIG: CHANGE THIS TO YOUR IMAGE PATH ---
# I've used an example image from the dataset.
# Replace this with the full path to any image you want to test.
YOUR_IMAGE_PATH = 'testImages/1.png'
MODEL_PATH = 'final_model.keras'

# Model input dimensions (must match the trained model)
IMG_HEIGHT = 256
IMG_WIDTH = 256

# --- CUSTOM OBJECT DEFINITION ---
# This is required to load your saved model successfully.
class CustomMeanIoU(tf.keras.metrics.MeanIoU):
    def __init__(self, num_classes, name=None, dtype=None, **kwargs):
        super(CustomMeanIoU, self).__init__(num_classes=num_classes, name=name, dtype=dtype)
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.argmax(y_pred, axis=-1)
        return super(CustomMeanIoU, self).update_state(y_true, y_pred, sample_weight)

# --- SINGLE IMAGE PREPROCESSING FUNCTION ---
def preprocess_single_image(image_path):
    """Loads and preprocesses a single image for model prediction."""
    image_string = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image_string, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    # Apply the same preprocessing used during training
    image = tf.keras.applications.resnet50.preprocess_input(image)
    # Add a batch dimension (e.g., shape from (256, 256, 3) to (1, 256, 256, 3))
    image = tf.expand_dims(image, axis=0)
    return image

# --- MAIN EXECUTION ---
print(f"--- Loading Model from '{MODEL_PATH}' ---")
try:
    # 1. Load the trained model
    loaded_model = keras.models.load_model(
        MODEL_PATH,
        custom_objects={"CustomMeanIoU": CustomMeanIoU}
    )
    print("Model loaded successfully.")

    print(f"\n--- Predicting mask for image: {YOUR_IMAGE_PATH} ---")
    
    # 2. Preprocess the single image
    input_image_tensor = preprocess_single_image(YOUR_IMAGE_PATH)
    
    # 3. Make a prediction
    pred_logits = loaded_model.predict(input_image_tensor)
    
    # 4. Process the prediction to get the final mask
    # Use argmax to get the class index (0 or 1) for each pixel
    pred_mask = tf.argmax(pred_logits, axis=-1)
    # Remove the batch dimension (from (1, 256, 256) to (256, 256))
    pred_mask = pred_mask[0]
    
    # 5. Visualize the results
    # Load the original image again for clean display
    original_image = Image.open(YOUR_IMAGE_PATH)
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.title("Input Image")
    plt.imshow(original_image)
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.title("Predicted Mask")
    plt.imshow(pred_mask, cmap='gray') # Use 'gray' colormap for binary mask
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

except FileNotFoundError:
    print(f"ERROR: Model file not found at '{MODEL_PATH}' or image not found at '{YOUR_IMAGE_PATH}'.")
    print("Please ensure the paths are correct.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")