# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 13:46:16 2025

@author: dhruba
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 13:46:16 2025

@author: dhruba
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

# -------------------------------
# Read Image
# -------------------------------
img = cv2.imread("Lena.jpg", 0)  # grayscale
h, w = img.shape

# -------------------------------
# Example Kernel (5x5 Gaussian)
# -------------------------------
kernel = np.array([
    [1,  4,  6,  4, 1],
    [4, 16, 24, 16, 4],
    [6, 24, 36, 24, 6],
    [4, 16, 24, 16, 4],
    [1,  4,  6,  4, 1]
], dtype=np.float32)



# -------------------------------
# Functions
# -------------------------------
def addborder(img, kernel):
    n = (kernel.shape[0]-1)//2
    bordered_img = cv2.copyMakeBorder(img, n, n, n, n, cv2.BORDER_CONSTANT, value=0)
    return bordered_img

def removeborder(img, kernel):
    n = (kernel.shape[0]-1)//2
    cropped_img = img[n:img.shape[0]-n, n:img.shape[1]-n]
    return cropped_img

def convolve(bordered_img, kernel):
    convolved_img = cv2.filter2D(bordered_img, ddepth=cv2.CV_32F, kernel=kernel)
    return convolved_img

def normalize_manual(img):
    min_val = np.min(img)
    max_val = np.max(img)
    
    if max_val - min_val == 0:
        return np.zeros_like(img, dtype=np.uint8)
    
    norm = (img - min_val) / (max_val - min_val)
    norm_img = (norm * 255).astype(np.uint8)
    
    return norm_img

# -------------------------------
# Processing Pipeline
# -------------------------------
bordered = addborder(img, kernel)
convolved = convolve(bordered, kernel)
cropped = removeborder(convolved, kernel)
normalized = normalize_manual(cropped)

# -------------------------------
# Show Results
# -------------------------------
plt.figure(figsize=(12,6))

plt.subplot(1,4,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(bordered, cmap='gray')
plt.title("Bordered Image")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(cropped, cmap='gray')
plt.title("Convolved Image")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(normalized, cmap='gray')
plt.title("Normalized Image")
plt.axis("off")

plt.tight_layout()
plt.show()




 
    

 

 
    
    


    