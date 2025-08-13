import cv2
import numpy as np
import matplotlib.pyplot as plt

def custom_threshold(image, T):
    # If pixel < T → 0, else → 255
    return np.where(image < T, 0, 255).astype(np.uint8)
def multi_threshold(image, T1, T2, low_val=0, mid_val=180, high_val=255):
    result = np.zeros_like(image, dtype=np.uint8)
    result[image < T1] = low_val
    result[(image >= T1) & (image < T2)] = mid_val
    result[image >= T2] = high_val
    return result
def sigmoid_threshold(image, T, k=0.05):
    # Normalize image to 0–1
    img_norm = image / 255.0
    # Sigmoid function centered at T
    sigmoid = 1 / (1 + np.exp(-k * (image - T)))
    # Scale back to 0–255
    return (sigmoid * 255).astype(np.uint8)

# Load grayscale image
img1 = cv2.imread(r'E:\DIP\treegray.jpg', cv2.IMREAD_GRAYSCALE)

#if img is None:
  #  raise ValueError("Image not found. Check the file path.")

# Apply custom threshold for three values
T1, T2, T3 = 80, 127, 180
binary1 = custom_threshold(img1, T1)
binary2 = custom_threshold(img1, T2)
binary3 = custom_threshold(img1, T3)
img2 = cv2.imread(r'E:\DIP\rose.jpg', cv2.IMREAD_GRAYSCALE)
# Apply multi-thresholding
T11, T22 = 50, 100
multi_thresh = multi_threshold(img2, T11, T22)
T111, T222 = 100,150
multi_thresh2 = multi_threshold(img2, T111, T222)
T1111, T2222 = 150, 200
multi_thresh3 = multi_threshold(img2, T1111, T2222)
img3 = cv2.imread(r'E:\tulip.jpg', cv2.IMREAD_GRAYSCALE)
t1, t2, t3 = 30, 50, 80
sigmoid_thresholded = sigmoid_threshold(img3, t1)
sigmoid_thresholded2 = sigmoid_threshold(img3, t2)
sigmoid_thresholded3 = sigmoid_threshold(img3, t3)

# Plot all results
plt.figure(figsize=(10, 6))

plt.subplot(3, 7, 1)
plt.imshow(img1, cmap='gray')
plt.title("Original Image")
plt.axis('off')


plt.subplot(3, 7, 2)
plt.imshow(binary1, cmap='gray')
plt.title(f"Thresholded (T={T1})")
plt.axis('off')
plt.subplot(3, 7, 3)
plt.hist(binary1.ravel(), bins=256, range=(0, 255), color='black')
plt.title("Histogram")
plt.subplot(3, 7, 4)
plt.imshow(binary2, cmap='gray')
plt.title(f"Thresholded (T={T2})")
plt.axis('off')
plt.subplot(3, 7, 5)
plt.hist(binary2.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 6)
plt.imshow(binary3, cmap='gray')
plt.title(f"Thresholded (T={T3})")
plt.axis('off')
plt.subplot(3, 7, 7)
plt.hist(binary3.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 8)
plt.imshow(img2, cmap='gray')
plt.title("Image2")
plt.axis('off')

plt.subplot(3, 7, 9)
plt.imshow(multi_thresh, cmap='gray')
plt.title('Multi-Threshold1')
plt.axis('off')
plt.subplot(3, 7, 10)
plt.hist(multi_thresh.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 11)
plt.imshow(multi_thresh2, cmap='gray')
plt.title('Multi-Threshold2')
plt.axis('off')
plt.subplot(3, 7, 12)
plt.hist(multi_thresh2.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 13)
plt.imshow(multi_thresh3, cmap='gray')
plt.title('Multi-Threshold3')
plt.axis('off')
plt.subplot(3, 7, 14)
plt.hist(multi_thresh3.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 15)
plt.imshow(img3, cmap='gray')
plt.title('Image3')
plt.axis('off')
plt.subplot(3, 7, 16)
plt.imshow(sigmoid_thresholded, cmap='gray')
plt.title('Sigmoid Threshold')
plt.axis('off')
plt.subplot(3, 7, 17)
plt.hist(sigmoid_thresholded.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 18)
plt.imshow(sigmoid_thresholded2, cmap='gray')
plt.title('Sigmoid Threshold2')
plt.axis('off')
plt.subplot(3, 7, 19)
plt.hist(sigmoid_thresholded2.ravel(), bins=256, range=(0, 255), color='black')
plt.subplot(3, 7, 20)
plt.imshow(sigmoid_thresholded3, cmap='gray')
plt.title('Sigmoid Threshold3')
plt.axis('off')
plt.subplot(3, 7, 21)
plt.hist(sigmoid_thresholded3.ravel(), bins=256, range=(0, 255), color='black')
plt.tight_layout()
plt.show() 