import cv2
import numpy as np


def show_image(image, title="Image"):
    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

image = cv2.imread("Lena.jpg", 0)
show_image(image, "Original Image")


def convolve(image: np.array, kernel: np.array) -> np.array:
    kernel = np.flip(kernel)  # flip both vertically and horizontally
    ih, iw = image.shape
    kh, kw = kernel.shape
    border_size = kh // 2

    img_bordered = cv2.copyMakeBorder(image, border_size, border_size, border_size, border_size, cv2.BORDER_CONSTANT)
    result = np.zeros((ih, iw), dtype=np.float32)

    for i in range(ih):
        for j in range(iw):
            region = img_bordered[i:i+kh, j:j+kw]
            result[i, j] = np.sum(region * kernel)
    return result


def gaussian_function(u, v, sigma=1):
    return (1 / (2 * np.pi * sigma**2)) * np.exp(-(u**2 + v**2) / (2 * sigma**2))

def derivative_kernel_x(size, sigma):
    kernel = np.zeros((size, size))
    k = size // 2
    for i in range(size):
        for j in range(size):
            x = i - k
            y = j - k
            g = gaussian_function(x, y, sigma)
            kernel[i, j] = -(y / sigma**2) * g
    kernel /= (np.sum(np.abs(kernel)) + 1e-12)
    return kernel

def derivative_kernel_y(size, sigma):
    kernel = np.zeros((size, size))
    k = size // 2
    for i in range(size):
        for j in range(size):
            x = i - k
            y = j - k
            g = gaussian_function(x, y, sigma)
            kernel[i, j] = -(x / sigma**2) * g
    kernel /= (np.sum(np.abs(kernel)) + 1e-12)
    return kernel


kernel_x = derivative_kernel_x(7, 1)
kernel_y = derivative_kernel_y(7, 1)

gx = convolve(image, kernel_x)
gy = convolve(image, kernel_y)

magnitude = np.sqrt(gx**2 + gy**2)        # Fixed exponent bug
direction = np.arctan2(gy, gx)            # in radians


grad_norm = np.round(cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
show_image(grad_norm, "Gradient Magnitude")


def non_max_suppression(magnitude, direction):
    Z = np.zeros_like(magnitude, dtype=np.float32)
    H, W = magnitude.shape
    angle = direction * 180. / np.pi
    angle[angle < 0] += 180

    for i in range(1, H-1):
        for j in range(1, W-1):
            q = 255
            r = 255

            # angle 0
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = magnitude[i, j+1]
                r = magnitude[i, j-1]
            # angle 45
            elif 22.5 <= angle[i,j] < 67.5:
                q = magnitude[i+1, j-1]
                r = magnitude[i-1, j+1]
            # angle 90
            elif 67.5 <= angle[i,j] < 112.5:
                q = magnitude[i+1, j]
                r = magnitude[i-1, j]
            # angle 135
            elif 112.5 <= angle[i,j] < 157.5:
                q = magnitude[i-1, j-1]
                r = magnitude[i+1, j+1]

            if (magnitude[i,j] >= q) and (magnitude[i,j] >= r):
                Z[i,j] = magnitude[i,j]
            else:
                Z[i,j] = 0
    return Z

nms = non_max_suppression(magnitude, direction)
nms_norm = np.round(cv2.normalize(nms, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
show_image(nms_norm, "Non-Max Suppressed")


def hysteresis(image, low=50, high=100):
    strong = 255
    weak = 128
    result = np.zeros_like(image, dtype=np.uint8)

 
    result[image >= high] = strong
    result[(image >= low) & (image < high)] = weak

    H, W = image.shape
    changed = True
    while changed:
        changed = False
        for i in range(1, H-1):
            for j in range(1, W-1):
                if result[i,j] == weak:
                    if 255 in result[i-1:i+2, j-1:j+2]:
                        result[i,j] = strong
                        changed = True
    result[result != strong] = 0
    return result

canny_manual = hysteresis(nms_norm, low=50, high=100)
show_image(canny_manual, "Manual Canny Edge Detection")


edges_cv = cv2.Canny(image, 50, 100)
show_image(edges_cv, "OpenCV Canny")



