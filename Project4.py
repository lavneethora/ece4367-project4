from PIL import Image
from matplotlib import image
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from scipy.signal import find_peaks

#convert the image in a gray scale image
def convert_to_grayscale(image_array):
    
    gray = (0.2989 * image_array[:, :, 0].astype(float) +
            0.5870 * image_array[:, :, 1].astype(float) +
            0.1140 * image_array[:, :, 2].astype(float))
    
    return gray

def binary_threshold(image_array, threshold=128):
    binary = (image_array >= threshold).astype(np.uint8) * 255
    return binary

def image_gradient(image_array):
    image_array = image_array.astype(float)

    #Define horizontal kernel (sobel operator)
    Kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]])

    #Define vertical kernel (sobel operator)
    Ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]])

    #Apply convolution with Sobel kernels
    Gx = convolve2d(image_array, Kx, mode='same', boundary='symm')
    Gy = convolve2d(image_array, Ky, mode='same', boundary='symm')

    #Compute gradient magnitude
    G = np.sqrt(Gx**2 + Gy**2)
    Angle = np.arctan2(Gy, Gx)
    return G, Angle

def smooth_by_integration(image_array):
    image_array = image_array.astype(float)
    kernel = np.ones((3, 3)) / 9.0
    smoothed = convolve2d(image_array, kernel, mode='same', boundary='symm')
    return smoothed

def image_histogram(image_array, angle = False):
    if angle:
        histogram = np.zeros(360, dtype=int)
        image_array = image_array.astype(float)
        image_array = (np.degrees(image_array) + 360) % 360
        image_array = np.clip(image_array.astype(int), 0, 359)

        for i in range(image_array.shape[0]):
            for j in range(image_array.shape[1]):
                histogram[image_array[i, j]] += 1

        peaks, properties = find_peaks(histogram, prominence=1000)
        localminimo = None
    else:
        histogram = np.zeros(256, dtype=int)
        image_array = image_array.astype(int)
        image_array = np.clip(image_array, 0, 255)

        for i in range(image_array.shape[0]):
            for j in range(image_array.shape[1]):
                histogram[image_array[i, j]] += 1

        peaks, properties = find_peaks(histogram, prominence=5000)
        left_peak = peaks[0]
        right_peak = peaks[-1]

        localminimo = left_peak + np.argmin(histogram[left_peak:right_peak+1])
    
    return histogram, localminimo, peaks

def rotate_image(image_array, angle):
    angle = -angle * 180 / np.pi
    image_pil = Image.fromarray(image_array)
    rotated_image = image_pil.rotate(angle, expand=True)
    return np.array(rotated_image)



#Alorithm 
#1. Import the image or use the camera to take the photo
img = Image.open('Test_Images/Testimage1.tif')
img_RGB = img.convert('RGB')
img_array = np.array(img_RGB)

#1.1 Display the image
plt.imshow(img, cmap='gray')
plt.axis('off')
plt.title('Original Image')
plt.show()

#2. Convert the image in gray scale
img_gray = convert_to_grayscale(img_array)

#2.1 Display the gray scale image
plt.imshow(img_gray, cmap='gray')
plt.axis('off')
plt.title('Gray Scale Image')
plt.show()

#3. Smooth the gray scale image by integration
img_smooth = smooth_by_integration(img_gray)

#3.1 Display the smoothed image
plt.imshow(img_smooth, cmap='gray')
plt.axis('off')
plt.title('Smoothed Image')
plt.show()

#4. Compute the histogram of the smoothed image and determine the local minimum
histogram, localminimo, peaks = image_histogram(img_smooth)

#4.1 Display the histogram
plt.plot(histogram)
plt.bar(range(256), histogram)
plt.title('Histogram smoothed image')
plt.show()

#5. Apply binary thresholding using the local minimum from the histogram
img_bin = binary_threshold(img_smooth, threshold=localminimo)

#5.1 Display the binary image
plt.imshow(img_bin, cmap='gray')
plt.axis('off')
plt.title('Binary Image')
plt.show()

#6. Apply gradient to detect edges and angles
img_edges, img_angles = image_gradient(img_bin)

#6.1 Display the edges detected image
plt.imshow(img_edges, cmap='gray')
plt.axis('off')
plt.title('Edges Detected Image')
plt.show()

#6.2 Display the gradient angles image
plt.imshow(img_angles, cmap='gray')
plt.axis('off')
plt.title('Gradient Angles Image')
plt.show()

#7. Compute the histogram for angles
angle_histogram, angle_localminimo, angle_peaks = image_histogram(img_angles, angle=True)
print(angle_peaks)
print(angle_histogram)

#7.1 Display the histogram for angles
plt.plot(angle_histogram)
plt.bar(range(360), angle_histogram)
plt.title('Histogram Gradient Angles Image')
plt.show()

#8. Perform the rotation based on the dominant angle
dominant_angle = min(-angle_peaks)
img_rotated = rotate_image(img_array, dominant_angle)

#8.1 Display the rotated image
plt.imshow(img_rotated, cmap='gray')
plt.axis('off')
plt.title('Rotated Image')
plt.show()




