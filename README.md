# Multimedia
# Image Conversion Lab Viewer

## 1. Project Overview
Image Conversion Lab Viewer is a desktop application developed using Python. It allows users to apply different image processing and image conversion techniques through a simple and interactive graphical user interface.

The project combines image processing operations from Lab 3, Lab 4, Lab 5, and Lab 6 into one application.

Users can upload an image, select a conversion technique, compare the original image with the processed image, and download the result.

## 2. Technologies Used
- Python
- OpenCV (cv2)
- NumPy
- Scikit-image
- Matplotlib
- PyQt5

## 3. Project Features
- Upload images from the computer.
- Drag and drop images into the application.
- Apply different image processing techniques.
- Compare the original and processed images.
- View images side by side.
- Use a draggable slider to compare image results.
- Download processed images in PNG or JPG format.
- Keyboard shortcuts for easier interaction.

## 4. Image Processing Techniques

### Section 1 – Lab 3
1. **BGR to RGB:** Converts an image from BGR color format to RGB.
2. **RGB to Grayscale:** Converts a colored image into a grayscale image.
3. **Grayscale to Binary:** Converts a grayscale image into a binary image using thresholding.

### Section 2 – Lab 4
1. **Image Cropping:** Extracts a specific region from the original image.
2. **Image Rescaling:** Changes the image size using a scaling factor.
3. **Image Resizing:** Resizes the image to specific dimensions using Scikit-image.
4. **Image Quantization:** Reduces the number of intensity levels in the image to simplify its colors.

### Section 3 – Lab 5
1. **BGR to CMY:** Converts the image into the CMY color model.
2. **RGB to CMYK:** Converts the image into the CMYK color model.
3. **BGR to HSV:** Converts the image into the HSV color model.
4. **Grayscale Histogram:** Displays a histogram representing the distribution of grayscale pixel intensities.

### Section 4 – Lab 6
1. **BGR to CMY:** Applies CMY color conversion.
2. **RGB to CMYK:** Converts the image into the CMYK color model.
3. **BGR to HSV:** Converts the image into the HSV color model.

## 5. Code Structure

The project is organized into several main parts:

- **Imports:** Imports the required Python libraries.
- **Shared Helper Functions:** Handles image formatting and color conversion.
- **Conversion Functions:** Contains all image processing techniques.
- **Registry:** Organizes the conversion functions into sections.
- **User Interface (UI):** Creates the graphical interface using PyQt5.
- **Main Window:** Controls image uploading, processing, comparison, and downloading.
- **Main Function:** Starts the application.

## 6. How to Run the Project

First, install the required libraries:

```bash
pip install numpy opencv-python scikit-image matplotlib PyQt5
```

Then run the Python file:

```bash
python main.py
```

## 7. How to Use the Application

1. Open the application.
2. Click **Upload Image** or drag and drop an image.
3. Select any image processing technique from the sidebar.
4. View the processed image and compare it with the original.
5. Click **Download New Image** to save the result.

## 8. Conclusion

This project provides an interactive way to understand and apply different image processing and color conversion techniques. It combines several laboratory exercises into one desktop application with an easy-to-use graphical interface.
