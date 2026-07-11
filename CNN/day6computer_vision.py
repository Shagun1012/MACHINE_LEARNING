import cv2
import matplotlib.pyplot as plt
image = cv2.imread(r"baboon.jpg")
if image is None:
    print("Image not found!")
else:
# Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()

# Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')
plt.show() 
# Resize 
resize = cv2.resize(image, (300, 300)) 
resize_rgb = cv2.cvtColor(resize, cv2.COLOR_BGR2RGB) 
plt.imshow(resize_rgb) 
plt.title("Resized Image") 
plt.axis("off") 
plt.show() 

# blur
gaussian = cv2.GaussianBlur(image_rgb, (7, 7), 0) 
plt.imshow(gaussian) 
plt.title("Gaussian Blur") 
plt.axis("off") 
plt.show()

# edge detection
edges = cv2.Canny(gray, 100, 200) 
plt.imshow(edges, cmap='gray') 
plt.title('Edge Detection') 
plt.axis('off') 
plt.show() 
# Threshold (IMPORTANT FIX) 
ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY) 
plt.imshow(binary, cmap='gray') 
plt.title("Binary Image") 
plt.axis('off') 
plt.show() 
# Save image
cv2.imwrite("binary_image.jpg", binary)