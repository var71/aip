import cv2
import matplotlib.pyplot as plt

image = cv2.imread("food.jpg", 0)
template = cv2.imread("template.jpg", 0)

result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)

min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

h, w = template.shape

top_left = max_loc
bottom_right = (top_left[0]+w, top_left[1]+h)

cv2.rectangle(image, top_left, bottom_right, 255, 2)

plt.imshow(image, cmap='gray')
plt.title("Template Matching Result")
plt.axis('off')
plt.show()
