import cv2
import numpy as np
import matplotlib.pyplot as plt
import math


img = cv2.imread("Lena.jpg", 0)
total_pixels = img.size
gray_levels = 256


def erlang_pdf(x, k, mu):
    if x < 0:
        return 0
    numerator = (x ** (k - 1)) * math.exp(-x / mu)
    denominator = (mu ** k) * math.factorial(k - 1)
    return numerator / denominator

k = 80
mu = 1.667
pdf_target = np.array([erlang_pdf(i, k, mu) for i in range(gray_levels)])
pdf_target /= pdf_target.sum()
cdf_target = np.cumsum(pdf_target)
hist_target = np.round(pdf_target * total_pixels).astype(int)


hist_orig = np.zeros(gray_levels, dtype=int)
for pixel in img.flatten():
    hist_orig[pixel] += 1
pdf_orig = hist_orig / hist_orig.sum()
cdf_orig = np.cumsum(pdf_orig)


mapping = np.zeros(gray_levels, dtype=np.uint8)
for i in range(gray_levels):
    mapping[i] = np.argmin(np.abs(cdf_target - cdf_orig[i]))


matched_img = mapping[img]


hist_matched = np.zeros(gray_levels, dtype=int)
for pixel in matched_img.flatten():
    hist_matched[pixel] += 1
pdf_matched = hist_matched / hist_matched.sum()
cdf_matched = np.cumsum(pdf_matched)


plt.figure(figsize=(18,16))


plt.subplot(4,3,1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(4,3,2)
plt.imshow(matched_img, cmap='gray')
plt.title("Matched Image")
plt.axis("off")


plt.subplot(4,3,3)
plt.axis("off")


plt.subplot(4,3,4)
plt.bar(range(gray_levels), hist_orig, color='gray')
plt.title("Histogram - Original")
plt.xlabel("Gray Level")
plt.ylabel("Pixel Count")

plt.subplot(4,3,5)
plt.bar(range(gray_levels), hist_matched, color='gray')
plt.title("Histogram - Matched")
plt.xlabel("Gray Level")
plt.ylabel("Pixel Count")

plt.subplot(4,3,6)
plt.bar(range(gray_levels), hist_target, color='blue')
plt.title("Histogram - Target (Erlang)")
plt.xlabel("Gray Level")
plt.ylabel("Pixel Count")


plt.subplot(4,3,7)
plt.plot(range(gray_levels), pdf_orig, color='black')
plt.title("PDF - Original")
plt.xlabel("Gray Level")
plt.ylabel("Probability")

plt.subplot(4,3,8)
plt.plot(range(gray_levels), pdf_matched, color='black')
plt.title("PDF - Matched")
plt.xlabel("Gray Level")
plt.ylabel("Probability")

plt.subplot(4,3,9)
plt.plot(range(gray_levels), pdf_target, color='blue')
plt.title("PDF - Target (Erlang)")
plt.xlabel("Gray Level")
plt.ylabel("Probability")


plt.subplot(4,3,10)
plt.plot(range(gray_levels), cdf_orig, color='red')
plt.title("CDF - Original")
plt.xlabel("Gray Level")
plt.ylabel("Cumulative Probability")

plt.subplot(4,3,11)
plt.plot(range(gray_levels), cdf_matched, color='red')
plt.title("CDF - Matched")
plt.xlabel("Gray Level")
plt.ylabel("Cumulative Probability")

plt.subplot(4,3,12)
plt.plot(range(gray_levels), cdf_target, color='green')
plt.title("CDF - Target (Erlang)")
plt.xlabel("Gray Level")
plt.ylabel("Cumulative Probability")

plt.tight_layout()
plt.show()



