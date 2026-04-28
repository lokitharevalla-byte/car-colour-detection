import cv2
import numpy as np

def detect_color(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([100, 150, 0])
    upper_blue = np.array([140, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    ratio = cv2.countNonZero(mask) / (img.size / 3)

    if ratio > 0.2:
        return "blue"
    return "other"