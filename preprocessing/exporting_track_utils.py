import cv2
import numpy as np
from tqdm import tqdm
# from datetime import datetime
import datetime
import os

def get_cropped_from_frame(frame, x1, y1, x2, y2, height, width):
    # if the cropped image is not out of bounds
    # check if each corner of the bounding box is inside the image
    # function that checks if a point is inside a rectangle
    # https://stackoverflow.com/questions/2752725/finding-whether-a-point-lies-inside-a-rectangle-or-not
    # check all 8 cases of the bounding box being out of bounds and fill the rest of the image with black

    # left side of the bounding box is out of bounds
    if (x1 < 0 and x2 > 0) and (y1 >= 0 and y2 <= height):
        # crop and fill rest with black
        crop_img = frame[y1:y2, 0:x2]
        crop_img = cv2.copyMakeBorder(crop_img, 0, 0, abs(x1), 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # right side of the bounding box is out of bounds
    elif (x1 >= 0 and x2 > width) and (y1 >= 0 and y2 <= height):
        crop_img = frame[y1:y2, x1:width]
        crop_img = cv2.copyMakeBorder(crop_img, 0, 0, 0, abs(x2 - width), cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # top side of the bounding box is out of bounds
    elif (y1 < 0 and y2 > 0) and (x1 >= 0 and x2 <= width):
        crop_img = frame[0:y2, x1:x2]
        crop_img = cv2.copyMakeBorder(crop_img, abs(y1), 0, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    # bottom side of the bounding box is out of bounds
    elif (y1 >= 0 and y2 > height) and (x1 >= 0 and x2 <= width):
        crop_img = frame[y1:height, x1:x2]
        crop_img = cv2.copyMakeBorder(crop_img, 0, abs(y2 - height), 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # top left corner of the bounding box is out of bounds
    elif (x1 < 0 and x2 > 0) and (y1 < 0 and y2 > 0):
        crop_img = frame[0:y2, 0:x2]
        crop_img = cv2.copyMakeBorder(crop_img, abs(y1), 0, abs(x1), 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # top right corner of the bounding box is out of bounds
    elif (x1 >= 0 and x2 > width) and (y1 < 0 and y2 > 0):
        crop_img = frame[0:y2, x1:width]
        crop_img = cv2.copyMakeBorder(crop_img, abs(y1), 0, 0, abs(x2 - width), cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # bottom left corner of the bounding box is out of bounds
    elif (x1 < 0 and x2 > 0) and (y1 >= 0 and y2 > height):
        crop_img = frame[y1:height, 0:x2]
        crop_img = cv2.copyMakeBorder(crop_img, 0, abs(y2 - height), abs(x1), 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # bottom right corner of the bounding box is out of bounds
    elif (x1 >= 0 and x2 > width) and (y1 >= 0 and y2 > height):
        crop_img = frame[y1:height, x1:width]
        crop_img = cv2.copyMakeBorder(crop_img, 0, abs(y2 - height), 0, abs(x2 - width), cv2.BORDER_CONSTANT, value=[0, 0, 0])
    # the bounding box is inside the image
    else:
        crop_img = frame[y1:y2, x1:x2]

    return crop_img

def get_square_crop(x1, y1, x2, y2, percent_offset):
    x_diff = x2 - x1
    y_diff = y2 - y1
    diff = abs(x_diff - y_diff)
    half_diff = diff // 2
    if x_diff > y_diff:
        diff_percent = x_diff * percent_offset
        # now make it 10% bigger, putting an offset on the bounding box 
        y1 -= int(half_diff + diff_percent)
        y2 += int(half_diff + diff_percent)
        x1 -= int(diff_percent)
        x2 += int(diff_percent )
    else:
        diff_percent = y_diff * percent_offset

        x1 -= int(half_diff + diff_percent)
        x2 += int(half_diff + diff_percent)
        y1 -= int(diff_percent)
        y2 += int(diff_percent)


    return x1, y1, x2, y2

# now combine the two functions
# - make sure the bounding box is square and with offset by first changing the x1, y1, x2, y2 values 
# - then make sure that when the chicken goes out of bounds, the crop is still made and the rest of the image is filled with black

def get_crop(frame, x1, y1, x2, y2, height, width, percent_offset):
    x1, y1, x2, y2 = get_square_crop(x1, y1, x2, y2, percent_offset)
    crop_img = get_cropped_from_frame(frame, x1, y1, x2, y2, height, width)
    return crop_img, x1, y1, x2, y2
