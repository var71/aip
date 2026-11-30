import cv2
import numpy as np
from matplotlib import pyplot as plt

def apply_gaussian_blur(image_path, kernel_size=(5, 5)):
    # Read the image
    image = cv2.imread(image_path)

    # Convert the image to RGB (OpenCV uses BGR by default)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Apply Gaussian blur
    smoothed_image = cv2.GaussianBlur(image_rgb, kernel_size, 0)

    # Display the original and smoothed images
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(image_rgb)
    plt.title('Original Image')

    plt.subplot(1, 2, 2)
    plt.imshow(smoothed_image)
    plt.title('Smoothed Image')
    plt.show()
    return smoothed_image

image_path = "sample.jpg"
smoothed_image = apply_gaussian_blur(image_path, kernel_size=(5, 5))
