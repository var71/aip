import cv2
import numpy as np
import matplotlib.pyplot as plt

def edge_based_segmentation(image_path):
    
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150)

    plt.figure(figsize=(10, 4))
    plt.subplot(121)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')

    plt.subplot(122)
    plt.imshow(edges, cmap='gray')
    plt.title('Edge-based Segmentation')

    plt.show()

def region_based_segmentation(image_path):
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blurred, 127, 255, cv2.ADAPTIVE_THRESH_MEAN_C)

    plt.figure(figsize=(10, 4))
    plt.subplot(121)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')

    plt.subplot(122)
    plt.imshow(thresh, cmap='gray')
    plt.title('Region-based Segmentation')

    plt.show()

def shape_detection(image_path):
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    lines = cv2.HoughLinesP(gray, 1, np.pi / 180, threshold=50, minLineLength=50, maxLineGap=5)

    line_img = image.copy()
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(line_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=5, maxRadius=50)

    circle_img = image.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            cv2.circle(circle_img, (i[0], i[1]), i[2], (0, 255, 0), 2)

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
    edge_based_segmentation(image_path)
    region_based_segmentation(image_path)
    shape_detection(image_path)
if __name__ == "__main__":
    main()


