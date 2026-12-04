import cv2
import numpy as np

img = cv2.imread('test.png')

img_float = img.astype(np.float32)

img_log = (np.log(img_float+1)/(np.log(1+np.max(img_float))))*255

img_log = np.array(img_log, dtype=np.uint8)

cv2.imshow('log_image', img_log)
cv2.imshow('original_img', img)

cv2.waitKey(0)
cv2.destroyAllWindows()
