import cv2
import matplotlib.pyplot as plt

# Read original image
original = cv2.imread(r"baboon.jpg")

# Read watermark image
watermark = cv2.imread(r"bakery.jpg")

# Check if images are loaded
if original is None:
    print("Original image not found!")
    exit()

if watermark is None:
    print("Watermark image not found!")
    exit()

# Resize watermark to match original image size
watermark = cv2.resize(watermark, (original.shape[1], original.shape[0]))
watermarked = cv2.addWeighted(original, 0.7, watermark, 0.3, 0)
# Convert BGR to RGB
original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
watermark_rgb = cv2.cvtColor(watermark, cv2.COLOR_BGR2RGB)
watermarked_rgb = cv2.cvtColor(watermarked, cv2.COLOR_BGR2RGB)
# Display images
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(watermarked_rgb)
plt.title("Watermark Image")
plt.axis("off")

plt.show()
alpha = 0.3  # same alpha used earlier

# cv2.subtract(src1, src2) -> subtract pixel values
extracted = cv2.subtract(watermarked, original)

# Divide by alpha to recover watermark
extracted = extracted / alpha

# Clip values to valid range (0-255)
# np.clip(array, min, max)

# Step 3: Convert BGR to RGB for matplotlib display
original_rgb =cv2.cvtColor(original,cv2.COLOR_BGR2RGB)

watermarked_rgb =cv2.cvtColor(watermarked,cv2.COLOR_BGR2RGB)