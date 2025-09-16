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


    new_img = []
    for i in range(rows):
        new_row = []
        for j in range(cols):
            new_row.append(0)
        new_img.append(new_row)

   
    cdf_scaled = []
    for i in range(256):
        cdf_scaled.append(int(cdf[i] * 255))

    
    for i in range(rows):
        for j in range(cols):
            new_img[i][j] = cdf_scaled[img[i][j]]

    return new_img





rows = len(b)
cols = len(b[0])
total_pixels = rows * cols



hist_v = gethist(v)
pdf_v = getpdf(hist_v, total_pixels)
cdf_v = getcdf(pdf_v)
v_eq = map_pixels(cdf_v, v)


hist_b = gethist(b)
pdf_b = getpdf(hist_b, total_pixels)
cdf_b = getcdf(pdf_b)
b_eq = map_pixels(cdf_b, b)


hist_g = gethist(g)
pdf_g = getpdf(hist_g, total_pixels)
cdf_g = getcdf(pdf_g)
g_eq = map_pixels(cdf_g, g)


hist_r = gethist(r)
pdf_r = getpdf(hist_r, total_pixels)
cdf_r = getcdf(pdf_r)
r_eq = map_pixels(cdf_r, r)




b_eq = np.array(b_eq, dtype=np.uint8)
g_eq = np.array(g_eq, dtype=np.uint8)
r_eq = np.array(r_eq, dtype=np.uint8)
v_eq=np.array(v_eq, dtype=np.uint8)


img_eq = cv2.merge([b_eq, g_eq, r_eq])
v_eq = cv2.merge([h, s, v_eq])
hsv_eq= cv2.cvtColor(v_eq, cv2.COLOR_HSV2BGR)



gray_orig = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_eq   = cv2.cvtColor(img_eq, cv2.COLOR_BGR2GRAY)

hist_orig = gethist(gray_orig)
hist_eq   = gethist(gray_eq)




plt.figure(figsize=(14,8))


plt.subplot(2,3,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(cv2.cvtColor(img_eq, cv2.COLOR_BGR2RGB))
plt.title("Equalized RGB Channels")
plt.axis("off")

plt.subplot(2,3,3)
plt.imshow(cv2.cvtColor(hsv_eq, cv2.COLOR_BGR2RGB))
plt.title("Equalized HSV (V channel)")
plt.axis("off")


plt.subplot(2,3,4)
plt.plot(hist_orig, color='black')
plt.title("Histogram - Original (Grayscale)")
plt.xlabel("Pixel Intensity (0-255)")
plt.ylabel("Frequency")

plt.subplot(2,3,5)
plt.plot(hist_eq, color='black')
plt.title("Histogram - Equalized (Grayscale)")
plt.xlabel("Pixel Intensity (0-255)")
plt.ylabel("Frequency")


plt.subplot(2,3,6)
plt.axis("off") 

plt.tight_layout()
plt.show()

