import cv2
import numpy as np
import matplotlib.pyplot as plt

def edge_based_segmentation(image_path):
    # Read the image
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Canny edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Display the original image and edges
    plt.figure(figsize=(10, 4))
    plt.subplot(121)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')

    plt.subplot(122)
    plt.imshow(edges, cmap='gray')
    plt.title('Edge-based Segmentation')

    plt.show()

def region_based_segmentation(image_path):
    # Read the image
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Apply adaptive thresholding for region-based segmentation
    _, thresh = cv2.threshold(blurred, 127, 255, cv2.ADAPTIVE_THRESH_MEAN_C)

    # Display the original image and region-based segmentation result
    plt.figure(figsize=(10, 4))
    plt.subplot(121)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')

    plt.subplot(122)
    plt.imshow(thresh, cmap='gray')
    plt.title('Region-based Segmentation')

    plt.show()

def shape_detection(image_path):
    # Read the image
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply HoughLinesP for line detection
    lines = cv2.HoughLinesP(gray, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=5)

    # Draw detected lines on the image
    line_img = image.copy()
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(line_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Apply HoughCircles for circle detection
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=5, maxRadius=50)

    # Draw detected circles on the image
    circle_img = image.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            cv2.circle(circle_img, (i[0], i[1]), i[2], (0, 255, 0), 2)

    # Display images with detected lines and circles
    plt.figure(figsize=(12, 4))
    plt.subplot(131)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')

    plt.subplot(132)
    plt.imshow(cv2.cvtColor(line_img, cv2.COLOR_BGR2RGB))
    plt.title('Line Detection')

    plt.subplot(133)
    plt.imshow(cv2.cvtColor(circle_img, cv2.COLOR_BGR2RGB))
    plt.title('Circle Detection')

    plt.show()

def main():
    image_path = "sample.jpg"
    
    # Edge-based Segmentation
    edge_based_segmentation(image_path)

    # Region-based Segmentation
    region_based_segmentation(image_path)

    # Shape Detection (Lines and Circles)
    shape_detection(image_path)

if __name__ == "__main__":
    main()


