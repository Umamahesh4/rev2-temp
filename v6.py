import os
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2

# --- CONFIG: CHANGE THIS TO YOUR IMAGE PATH ---
YOUR_IMAGE_PATH = 'testImages/2.png'
MODEL_PATH = 'final_model.keras'

# Model input dimensions
IMG_HEIGHT = 256
IMG_WIDTH = 256

# --- CUSTOM OBJECT DEFINITION ---
class CustomMeanIoU(tf.keras.metrics.MeanIoU):
    def __init__(self, num_classes, name=None, dtype=None, **kwargs):
        super(CustomMeanIoU, self).__init__(num_classes=num_classes, name=name, dtype=dtype)
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.argmax(y_pred, axis=-1)
        return super(CustomMeanIoU, self).update_state(y_true, y_pred, sample_weight)

# --- SINGLE IMAGE PREPROCESSING FUNCTION ---
def preprocess_single_image(image_path):
    print(f"[*] Preprocessing image: {image_path}")
    image_string = tf.io.read_file(image_path)
    image = tf.image.decode_image(image_string, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.keras.applications.resnet50.preprocess_input(image)
    image = tf.expand_dims(image, axis=0)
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
    pred_logits = loaded_model.predict(input_image_tensor)
    
    # 4. Process the prediction to get the initial mask
    pred_mask = tf.argmax(pred_logits, axis=-1)[0]
    pred_mask_numpy = pred_mask.numpy().astype(np.uint8)

    # 5. Load the low-res image for GrabCut
    original_image_cv2 = cv2.imread(YOUR_IMAGE_PATH)
    if original_image_cv2 is None:
        raise FileNotFoundError(f"OpenCV could not read the image at {YOUR_IMAGE_PATH}")
    resized_image_cv2 = cv2.resize(original_image_cv2, (IMG_WIDTH, IMG_HEIGHT))
    
    print("\n--- Stage 2: Refining Mask with OpenCV GrabCut ---")

    # 6. Create a nuanced mask for GrabCut
    grabcut_mask = np.full(pred_mask_numpy.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    # THIS IS THE CORRECTED LINE
    grabcut_mask[pred_mask_numpy == 1] = cv2.GC_PR_FGD
    kernel = np.ones((5, 5), np.uint8)
    eroded_mask = cv2.erode(pred_mask_numpy, kernel, iterations=3)
    grabcut_mask[eroded_mask == 1] = cv2.GC_FGD
    
    # 7. Run the GrabCut algorithm
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(resized_image_cv2, grabcut_mask, None, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_MASK)
    
    # 8. Create, combine, and clean the final mask
    grabcut_refined_mask = np.where((grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD), 1, 0).astype('uint8')
    
    # Combine masks to restore hands
    combined_mask = cv2.bitwise_or(grabcut_refined_mask, pred_mask_numpy)
    
    # --- FINAL TWEAK: Use Morphological Opening to remove small noise artifacts ---
    # This cleans up tiny dots and stray pixels from the mask
    opening_kernel = np.ones((3, 3), np.uint8)
    final_low_res_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, opening_kernel, iterations=2)
    print("[*] Created, combined, and cleaned the final low-res mask.")

    # --- Stage 3: Create High-Quality Final Image ---
    print("\n--- Stage 3: Upscaling and Smoothing for a 'Crystal Clear' Result ---")
    
    # 9. Load original FULL-RESOLUTION image
    full_res_image = cv2.imread(YOUR_IMAGE_PATH)
    h, w, _ = full_res_image.shape
    print(f"[*] Loaded full-resolution image ({w}x{h}).")

    # 10. Upscale and Smooth (Feather) the final cleaned mask
    upscaled_mask = cv2.resize(final_low_res_mask, (w, h), interpolation=cv2.INTER_CUBIC)
    
    feathered_mask = cv2.GaussianBlur(upscaled_mask, (15, 15), 0)
    print("[*] Upscaled and feathered the mask for smooth edges.")

    # 11. Apply the smooth mask to the full-resolution image
    final_mask_3d = feathered_mask[:, :, np.newaxis]
    high_res_result = full_res_image.astype(float) * final_mask_3d
    high_res_result = high_res_result.astype(np.uint8)
    
    # 12. Save the final image to a file with transparency
    alpha_channel = (feathered_mask * 255).astype(np.uint8)
    high_res_result_rgba = cv2.cvtColor(high_res_result, cv2.COLOR_BGR2BGRA)
    high_res_result_rgba[:, :, 3] = alpha_channel
    cv2.imwrite("final_result.png", high_res_result_rgba)
    print("[SUCCESS] Saved high-resolution transparent image to 'final_result.png'")

    # --- Display Results ---
    print("\n--- Displaying Results ---")
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.title("Input Image")
    plt.imshow(cv2.cvtColor(original_image_cv2, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.title("Model's Predicted Mask")
    plt.imshow(pred_mask_numpy, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.title("Final Cleaned Mask (Low-Res)")
    plt.imshow(final_low_res_mask, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.title("Final 'Crystal Clear' Result")
    plt.imshow(cv2.cvtColor(high_res_result, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.tight_layout()
    plt.show()

except FileNotFoundError as e:
    print(f"ERROR: File not found. {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")