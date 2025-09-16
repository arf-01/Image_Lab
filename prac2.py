# -*- coding: utf-8 -*-
"""
Created on Thu Sep 11 14:30:39 2025
@author: dhruba
"""

import cv2
import numpy as np
import matplotlib.pyplot as plot

# Read the image (color)
img = cv2.imread("buildings.jpg")



# Split into B, G, R channels
b, g, r = cv2.split(img)

# Define a sharpening kernel
kernel = np.array([[0, -1,  0],
                   [-1, 5, -1],
                   [0, -1,  0]], dtype=np.float32)

# Apply filter2D on each channel
b_f = cv2.filter2D(b, -1, kernel)
g_f = cv2.filter2D(g, -1, kernel)
r_f = cv2.filter2D(r, -1, kernel)

# Merge the filtered channels
out = cv2.merge([b_f, g_f, r_f])

# Convert BGR to RGB for matplotlib display
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

# Plot the original and filtered images side by side
plot.figure(figsize=(10, 5))

plot.subplot(1, 2, 1)
plot.title('Original Image')
plot.imshow(img_rgb)
plot.axis('off')

plot.subplot(1, 2, 2)
plot.title('Sharpened Image')
plot.imshow(out_rgb)
plot.axis('off')

plot.tight_layout()
plot.show()




