import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("buildings.jpg")


b, g, r = cv2.split(img)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


h, s, v = cv2.split(hsv)

def gethist(image):
    hist = [0] * 256
    for i in range(len(image)):
        for j in range(len(image[0])):
            pixel_val = image[i][j]
            hist[pixel_val] += 1
    return hist


def getpdf(hist, total_pixels):
    pdf = [0] * 256
    for i in range(256):
        pdf[i] = hist[i] / total_pixels
    return pdf


def getcdf(pdf):
    cdf = [0] * 256
    tot = 0
    for i in range(256):
        tot += pdf[i]
        cdf[i] = tot
    return cdf


def map_pixels(cdf, img):
    rows = len(img)
    cols = len(img[0])

    # Initialize new image
    new_img = []
    for i in range(rows):
        new_row = []
        for j in range(cols):
            new_row.append(0)
        new_img.append(new_row)

    # Scale CDF to 0-255
    cdf_scaled = []
    for i in range(256):
        cdf_scaled.append(int(cdf[i] * 255))

    # Map pixels
    for i in range(rows):
        for j in range(cols):
            new_img[i][j] = cdf_scaled[img[i][j]]

    return new_img





rows = len(b)
cols = len(b[0])
total_pixels = rows * cols


#hsv v channel
hist_v = gethist(v)
pdf_v = getpdf(hist_v, total_pixels)
cdf_v = getcdf(pdf_v)
v_eq = map_pixels(cdf_v, v)

# Blue channel
hist_b = gethist(b)
pdf_b = getpdf(hist_b, total_pixels)
cdf_b = getcdf(pdf_b)
b_eq = map_pixels(cdf_b, b)

# Green channel
hist_g = gethist(g)
pdf_g = getpdf(hist_g, total_pixels)
cdf_g = getcdf(pdf_g)
g_eq = map_pixels(cdf_g, g)

# Red channel
hist_r = gethist(r)
pdf_r = getpdf(hist_r, total_pixels)
cdf_r = getcdf(pdf_r)
r_eq = map_pixels(cdf_r, r)


# Step 6: Convert channels to NumPy arrays

b_eq = np.array(b_eq, dtype=np.uint8)
g_eq = np.array(g_eq, dtype=np.uint8)
r_eq = np.array(r_eq, dtype=np.uint8)
v_eq=np.array(v_eq, dtype=np.uint8)


img_eq = cv2.merge([b_eq, g_eq, r_eq])
v_eq = cv2.merge([h, s, v_eq])
v_eq = cv2.cvtColor(v_eq, cv2.COLOR_HSV2BGR)







# -----------------------------
# Step 7: Display
# -----------------------------
plt.figure(figsize=(12,6))

# Original image
plt.subplot(1,3,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(cv2.cvtColor(img_eq, cv2.COLOR_BGR2RGB))
plt.title("Histogram Equalized RGB Channels")
plt.axis("off")

# Equalized image
plt.subplot(1,3,3)
plt.imshow(cv2.cvtColor(v_eq, cv2.COLOR_BGR2RGB))
plt.title("Histogram Equalized HSV (V channel)")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(cv2.cvtColor(v_eq))
plt.title("HSV")
plt.axis("off")






plt.tight_layout()
plt.show()
















