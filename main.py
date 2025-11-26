import numpy as np
import matplotlib.pyplot as plt
import cv2

import os

BOUNDING_POLYGON = [
    (270, 290),
    (220, 340),
    (200, 690),
    (300, 690),
    (560, 620),
    (720, 600),
    (800, 610),
    (910, 580),
    (750, 300),
]
PATH = "sample3.jpg"



# BOUNDING_POLYGON = [
#     (200, 400),
#     (600, 730),
#     (870, 420),
#     (650, 220),
#     (500, 250),
#     (400, 200),
# ]
# PATH = "sample.jpg"


# BOUNDING_POLYGON = [
#     (270, 200),
#     (270, 650),
#     (750, 750),
#     (930, 670),
#     (880, 500),
#     (900, 350),
# ]
# PATH = "sample2.jpg"


def mask_red(src, hue_tolerance=20, sv_tolerance=180):
    plt.figure(figsize=(15, 6))



    # Original
    plt.subplot(1, 3, 1)
    plt.imshow(src)
    plt.title("original")


    # Mask
    h,  s,  v  = cv2.split(cv2.cvtColor(src, cv2.COLOR_RGB2HSV).astype(np.int16))
    h0, s0, v0 = 0, 255, 255
    diff_hue = np.minimum(np.abs(h - h0), 180 - np.abs(h - h0))
    diff_total = np.sqrt((diff_hue / hue_tolerance) ** 2 + ((s - s0) / sv_tolerance) ** 2 + ((v - v0) / sv_tolerance) ** 2)
    mask = np.uint8(diff_total < 1) * 255

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("generated mask")


    # Result
    result = cv2.bitwise_and(src, src, mask=cv2.bitwise_not(mask))

    plt.subplot(1, 3, 3)
    plt.imshow(result)
    plt.title("mask applied")



    plt.show()
    return result


def generate_clusters(src, k=4, attempts=10):
    plt.figure(figsize=(12, 6))


    # Original
    plt.subplot(1, 2, 1)
    plt.imshow(src)
    plt.title("original")


    # Clusters
    pixels_flat_f32 = src.reshape((-1, 3))
    pixels_flat_f32 = np.float32(pixels_flat_f32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)

    _, label, center = cv2.kmeans(pixels_flat_f32, k, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    res = center[label.flatten()]
    result = res.reshape((src.shape))

    plt.subplot(1, 2, 2)
    plt.imshow(result)
    plt.title("clusterized")


    plt.show()
    return result


def generate_contours(process_image, display_image, polygon, area_threshold):
    plt.figure(figsize=(15, 6))


    gray = cv2.cvtColor(process_image, cv2.COLOR_RGB2GRAY)
    _, gray_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask = np.zeros_like(gray_binary)
    polygon_points = np.array(polygon, np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [polygon_points], 255)
    masked = cv2.bitwise_and(gray_binary, mask)

    contours, _ = cv2.findContours(masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= area_threshold]
    contourCount = len(contours)



    result_processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    result_overlayed = display_image.copy()

    color_polygon = (255, 255, 255)
    color_contour = (0, 255, 0) # TODO: maybe green on red is not the best combo?

    cv2.polylines(result_processed,  [polygon_points], True, color_polygon, 1)
    cv2.polylines(result_overlayed, [polygon_points], True, color_polygon, 1)

    cv2.drawContours(result_processed, contours, -1, color_contour, 1)
    cv2.drawContours(result_overlayed, contours, -1, color_contour, 1)



    # Contours
    plt.subplot(1, 3, 1)
    plt.imshow(result_processed)
    plt.title("contours")

    # Original
    plt.subplot(1, 3, 2)
    plt.imshow(display_image)
    plt.title("original")

    # Contours overlayed on original
    plt.subplot(1, 3, 3)
    plt.imshow(result_overlayed)
    plt.title("original overlayed")




    plt.show()
    return result_processed, result_overlayed, contourCount





def main():
    pixels_bgr = cv2.imread(PATH)
    pixels_rgb = cv2.cvtColor(pixels_bgr, cv2.COLOR_BGR2RGB)

    pixels_masked           = mask_red(pixels_rgb)
    pixels_clustered        = generate_clusters(pixels_masked, k=2)

    result, overlayed, contourCount = generate_contours(pixels_clustered, pixels_rgb, BOUNDING_POLYGON, 80)

    print("Detected buildings count: ", contourCount)
    os.makedirs("./out", exist_ok=True)
    cv2.imwrite("./out/processed.png", cv2.cvtColor(result,    cv2.COLOR_RGB2BGR))
    cv2.imwrite("./out/overlayed.png", cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))

main()
