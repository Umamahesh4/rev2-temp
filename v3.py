import os
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2 # <-- Import OpenCV

# --- CONFIG: CHANGE THIS TO YOUR IMAGE PATH ---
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
    print(f"[*] Preprocessing image: {image_path}")
    image_string = tf.io.read_file(image_path)
    # Use decode_image to handle both JPEG and PNG
    image = tf.image.decode_image(image_string, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    # Apply the same preprocessing used during training
    image = tf.keras.applications.resnet50.preprocess_input(image)
    # Add a batch dimension (e.g., shape from (256, 256, 3) to (1, 256, 256, 3))
    image = tf.expand_dims(image, axis=0)
    print(f"[*] Preprocessing complete. Final tensor shape: {image.shape}")
    return image

# --- MAIN EXECUTION ---
print("--- SCRIPT START ---")
try:
    # 1. Load the trained model
    print(f"--- Loading Model from '{MODEL_PATH}' ---")
    loaded_model = keras.models.load_model(
        MODEL_PATH,
        custom_objects={"CustomMeanIoU": CustomMeanIoU}
    )
    print("[SUCCESS] Model loaded successfully.")

    # 2. Preprocess the single image
    print(f"\n--- Stage 1: Predicting Mask with TensorFlow Model ---")
    input_image_tensor = preprocess_single_image(YOUR_IMAGE_PATH)

    # 3. Make a prediction
    print("[*] Making prediction with the loaded model...")
    pred_logits = loaded_model.predict(input_image_tensor)
    print(f"[*] Prediction complete. Logits shape: {pred_logits.shape}")

    # 4. Process the prediction to get the initial mask
    pred_mask = tf.argmax(pred_logits, axis=-1)
    pred_mask = pred_mask[0] # Remove the batch dimension
    pred_mask_numpy = pred_mask.numpy().astype(np.uint8) # Convert to NumPy array
    print(f"[*] Processed prediction into a binary mask. Shape: {pred_mask_numpy.shape}, Unique values: {np.unique(pred_mask_numpy)}")

    # --- Stage 2: Refine Mask with GrabCut ---
    print("\n--- Stage 2: Refining Mask with OpenCV GrabCut ---")

    # 5. Load the original image with OpenCV and resize it
    # GrabCut needs the image in BGR format and the same size as the mask
    original_image_cv2 = cv2.imread(YOUR_IMAGE_PATH)
    if original_image_cv2 is None:
        raise FileNotFoundError(f"OpenCV could not read the image at {YOUR_IMAGE_PATH}")
    resized_image_cv2 = cv2.resize(original_image_cv2, (IMG_WIDTH, IMG_HEIGHT))
    print(f"[*] Loaded and resized image for GrabCut. Shape: {resized_image_cv2.shape}")

    # 6. <<< MODIFIED SECTION TO FIX MISSING HANDS >>>
    # Create a more nuanced mask for GrabCut from the model's prediction
    print("[*] Creating nuanced initial mask for GrabCut to protect the hands...")

    # Initialize the mask, assuming everything is probable background to start
    grabcut_mask = np.full(pred_mask_numpy.shape, cv2.GC_PR_BGD, dtype=np.uint8)

    # Mark the area from the model's prediction as PROBABLE foreground
    grabcut_mask[pred_mask_numpy == 1] = cv2.GC_PR_FGD

    # Now, "erode" the model's mask to find the "core" of the person.
    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(pred_mask_numpy, kernel, iterations=3)

    # Mark this smaller, core area as DEFINITE foreground
    grabcut_mask[eroded_mask == 1] = cv2.GC_FGD
    
    print(f"    Unique values in GrabCut mask (0=Definite BG, 1=Definite FG, 2=Probable BG, 3=Probable FG): {np.unique(grabcut_mask)}")

    # 7. Run the GrabCut algorithm
    bgdModel = np.zeros((1, 65), np.float64) # Background model
    fgdModel = np.zeros((1, 65), np.float64) # Foreground model
    print("[*] Running GrabCut algorithm for 5 iterations...")
    cv2.grabCut(resized_image_cv2, grabcut_mask, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK)
    print("[*] GrabCut finished.")

    # 8. Create the final mask after GrabCut
    # The output `grabcut_mask` now contains 0, 1, 2, 3.
    # We create a new binary mask where all definite and probable foreground pixels are 1, and others are 0.
    final_mask = np.where((grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD), 1, 0).astype('uint8')
    print("[*] Created final binary mask from GrabCut output.")

    # 9. Apply the final mask to the image to remove the background
    result_image = resized_image_cv2 * final_mask[:, :, np.newaxis]
    print("[*] Applied final mask to image to isolate foreground.")


    # 10. Visualize the results
    print("\n--- Displaying Results ---")
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.title("Input Image")
    # Load with PIL for original color display in Matplotlib (RGB)
    plt.imshow(Image.open(YOUR_IMAGE_PATH))
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.title("Model's Predicted Mask")
    plt.imshow(pred_mask_numpy, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.title("GrabCut Refined Mask")
    plt.imshow(final_mask, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.title("Final Result (Background Removed)")
    # Convert result from OpenCV's BGR to RGB for correct Matplotlib display
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.tight_layout()
    plt.show()

except FileNotFoundError as e:
    print(f"ERROR: File not found. {e}")
    print("Please ensure the model and image paths are correct.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")