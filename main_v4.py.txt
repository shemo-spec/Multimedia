#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Conversion Lab Viewer  -  version 4
========================================

Same code and same conversions as main.py.  Only the window changed:
an animated midnight backdrop, glass cards, gold row icons, drag and drop,
and keyboard shortcuts.  One click on a conversion applies it straight
away, the panel shows the result either side by side with the original or
behind a draggable gold slider, and "Download New Image" writes the result
to disk as a PNG or JPG.

A desktop demo of the image-conversion code from Mohamed's lab folders
(Lab 3, Lab 4, Lab 5, Lab 6).

How the file is organised
-------------------------
The code below is split into four banner-commented blocks, one per lab folder:

    SECTION 1  ->  Lab 3
    SECTION 2  ->  Lab 4
    SECTION 3  ->  Lab 5
    SECTION 4  ->  Lab 6

Every conversion is its own function, named sectionN_..., defined inside its
section block, and each one carries a "# Source:" comment naming the exact
file and cell it was copied from.  The maths is his: same operations, same
constants (crop box, rescale factors, quantisation bins, thresholds).

REGISTRY (just above the UI) maps each section to its ordered list of
(label, function).  The sidebar is built from that dict, so a conversion is
named in exactly one place.

Display convention
------------------
Every conversion function takes a BGR numpy image (the array cv2.imread
returns) and returns a uint8, 3-channel numpy array ready to display.  The
returned channel order is the order his own "plt.imshow(...)" would have
shown on screen, which is how the notebooks displayed every result.
"""

import math
import os
import sys

import numpy as np
import cv2

from skimage.transform import resize, rescale
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from PyQt5.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    pyqtProperty,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QColor,
    QCursor,
    QFont,
    QImage,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QGraphicsDropShadowEffect,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


# =============================================================================
# SHARED HELPERS  (no conversion maths here - only display plumbing)
# =============================================================================
def _as_display_image(arr):
    """Return arr as uint8, 3 channels, safe to hand to the Result panel.

    Single-channel results are stacked into 3 channels so a grayscale or
    binary result shows as grey instead of failing.  Float results are the
    0..1 arrays his code produced after dividing by 255.
    """
    arr = np.asarray(arr)

    if arr.dtype.kind == "f":
        if arr.size and float(np.nanmax(arr)) <= 1.0001:
            arr = arr * 255.0
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        arr = np.stack((arr, arr, arr), axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] > 4:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


def _to_bgr(image):
    """Normalise whatever cv2.imread gave us into a 3-channel BGR array."""
    if image is None:
        raise ValueError("the file could not be read as an image")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError("the image has an unsupported shape")


# =============================================================================
#
#   SECTION 1  -  LAB 3
#   Folder: "Lab 3"   Notebook: Lab 3.ipynb
#   Conversions: BGR to RGB / RGB to Grayscale / Grayscale to Binary
#
# =============================================================================
def section1_bgr_to_rgb(bgr):
    # Source: Lab 3.ipynb, cell 8  (heading "**RGB Image**")
    # His lines:
    #     img = cv2.imread("/content/18c46b9408ee828b07f8614e205be2e1.jpg")
    #     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    #     plt.imshow(img)
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _as_display_image(img)


def section1_rgb_to_grayscale(bgr):
    # Source: Lab 3.ipynb, cell 20
    # (heading "**Convert RGB (BGR) Image To Gray Scale Image**")
    # His line reads the file straight into grayscale:
    #     img = cv2.imread("/content/flowers (2).jpg", cv2.IMREAD_GRAYSCALE)
    # IMREAD_GRAYSCALE is the same operation as cvtColor(BGR2GRAY), which is
    # what we apply to the image he already loaded.
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return _as_display_image(img)


def section1_grayscale_to_binary(bgr):
    # Source: Lab 3.ipynb, cell 22
    # (heading "**Convert Gray Scale Image To Binary Scale Image**")
    # His lines:
    #     gray_img = cv2.imread("/content/flowers (1).jpg", cv2.IMREAD_GRAYSCALE)
    #     thresh = 100
    #     ret, bi_img = cv2.threshold(gray_img, thresh, 255, 0)
    gray_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    thresh = 100
    ret, bi_img = cv2.threshold(gray_img, thresh, 255, 0)
    return _as_display_image(bi_img)


# =============================================================================
#
#   SECTION 2  -  LAB 4
#   Folder: "Lab 4"   Notebook: "Lab 4, 5.ipynb" and "Lab 4, 5.py"
#   Conversions: Image Cropping / Image Rescaling / Image Resizing (skimage)
#                / Image Quantization
#
# =============================================================================
def section2_image_cropping(bgr):
    # Source: Lab 4, 5.ipynb, cell 5  (heading "# **Image Cropping**")
    # His lines:
    #     img = cv2.cvtColor(cv2.imread("/content/flowers.jpg"), cv2.COLOR_BGR2RGB)
    #     croped_img = img[150:200, 300:400]
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    croped_img = img[150:200, 300:400]
    if croped_img.size == 0:
        raise ValueError(
            "the image is smaller than his crop box "
            "(rows 150:200, columns 300:400) - use a bigger image"
        )
    return _as_display_image(croped_img)


def section2_image_rescaling(bgr):
    # Source: Lab 4, 5.ipynb, cell 10  (heading "# **Image Rescaling**")
    # His lines:
    #     img = cv2.cvtColor(cv2.imread("/content/flowers.jpg"), cv2.COLOR_BGR2RGB)
    #     rescaled1 = rescale(img, 2)
    #     rescaled2 = rescale(img, 0.5)
    #     rescaled3 = rescale(img, 0.75)
    # The panel shows one result, so this function returns his rescaled2
    # (factor 0.5).  His other factors in the notebook are 2 and 0.75; the
    # exported "Lab 4, 5.py" uses 0.25, 0.5 and 0.75 instead.
    # channel_axis=-1 keeps the three colour channels: his Colab's older
    # scikit-image treated the colour axis as channels by default
    # (multichannel=True), which is the behaviour he saw on screen.  Current
    # scikit-image would otherwise shrink the colour axis to 2 as well.
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rescaled2 = rescale(img, 0.5, channel_axis=-1)
    return _as_display_image(rescaled2)


def section2_image_resizing(bgr):
    # Source: Lab 4, 5.py, block headed """# **Image Resizing**"""
    # His lines:
    #     img = cv2.imread("/content/flowers.jpg", cv2.IMREAD_GRAYSCALE)
    #     rows, columns = img.shape
    #     image_resized = resize(img, (rows//5, columns//6))
    # The .py export has no notebook cells, so the block heading is the
    # reference his folder gives.
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rows, columns = img.shape
    target = (rows // 5, columns // 6)
    if target[0] < 1 or target[1] < 1:
        raise ValueError(
            "the image is smaller than his resize target "
            "(rows//5, columns//6) - use a bigger image"
        )
    image_resized = resize(img, target)
    return _as_display_image(image_resized)


def section2_image_quantization(bgr):
    # Source: Lab 4, 5.py, block headed """# **Image Quantization**"""
    # His lines, kept exactly - same np.linspace / np.digitize / bin lookup:
    #     image = cv2.cvtColor(cv2.imread("/content/flowers.jpg"), cv2.COLOR_BGR2RGB)
    #     bins = np.linspace(0, image.max(), 2**5)   # 5 bit
    #     image1_digitization = np.digitize(image, bins)
    #     image1_digitization = (np.vectorize(bins.tolist().__getitem__)(
    #                            image1_digitization - 1).astype(int))
    # ...and then the same three steps again for 2**4, 2**3 and 2**2.
    # The panel shows one result, so this function returns his last one,
    # the 2**2 (4 levels) version - the strongest visible change.
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    bins = np.linspace(0, image.max(), 2**2)
    image4_digitization = np.digitize(image, bins)
    image4_digitization = (
        np.vectorize(bins.tolist().__getitem__)(image4_digitization - 1).astype(int)
    )
    return _as_display_image(image4_digitization)


# =============================================================================
#
#   SECTION 3  -  LAB 5
#   Folder: "Lab 5"   Notebooks: Lab 6.ipynb and lab_6_histogram.ipynb
#   Conversions: BGR to CMY / RGB (BGR) to CMYK / BGR to HSV
#                / Grayscale Histogram
#
#   These are the copies that live in his "Lab 5" folder.  The CMY cell there
#   splits the image as R, G, B (his Lab 6 folder copy splits B, G, R instead,
#   which is what Section 4 shows).
# =============================================================================
def section3_bgr_to_cmy(bgr):
    # Source: Lab 6.ipynb (Drive folder "Lab 5"), cell 2
    # (heading "# **Convert BGR Image To CMY**")
    # His lines:
    #     image = image / 255
    #     # B,G,R = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    #     R, G, B = cv2.split(image)
    #     C = 1 - R
    #     M = 1 - G
    #     Y = 1 - B
    #     cmy_image = cv2.merge([C,M,Y])
    #     cmy_image = (cmy_image * 255).astype(np.uint8)
    image = bgr / 255

    R, G, B = cv2.split(image)

    C = 1 - R
    M = 1 - G
    Y = 1 - B

    cmy_image = cv2.merge([C, M, Y])
    cmy_image = (cmy_image * 255).astype(np.uint8)
    return _as_display_image(cmy_image)


def section3_bgr_to_cmyk(bgr):
    # Source: Lab 6.ipynb (Drive folder "Lab 5"), cell 4
    # (heading "# **Convert RGB (BGR) Image To CMYK Image**")
    # His lines:
    #     rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    #     rgb_image = rgb_image / 255
    #     r, g, b = cv2.split(rgb_image)
    #     k = 1 - np.maximum(np.maximum(r,g),b)
    #     c = (1-r-k) / (1-k + 1e-10)
    #     m = (1-g-k) / (1-k + 1e-10)
    #     y = (1-b-k) / (1-k + 1e-10)
    #     cmyk_image = cv2.merge([c,m,y,k])
    #     cmyk_image = (cmyk_image * 255).astype(np.uint8)
    bgr_image = bgr
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    rgb_image = rgb_image / 255

    r, g, b = cv2.split(rgb_image)

    k = 1 - np.maximum(np.maximum(r, g), b)

    c = (1 - r - k) / (1 - k + 1e-10)
    m = (1 - g - k) / (1 - k + 1e-10)
    y = (1 - b - k) / (1 - k + 1e-10)

    cmyk_image = cv2.merge([c, m, y, k])

    cmyk_image = (cmyk_image * 255).astype(np.uint8)
    # Four channels: the panel shows the first three (C, M, Y).  When his
    # plt.imshow() saw this array it read it as RGBA, with K in the alpha
    # channel, so the C/M/Y colours are the ones he saw.
    return _as_display_image(cmyk_image)


def section3_bgr_to_hsv(bgr):
    # Source: Lab 6.ipynb (Drive folder "Lab 5"), cell 6
    # His heading says "# **Convert BGR To CMY**" but the line under it is
    # the HSV conversion.  Left exactly as he wrote it.
    #     image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    #     plt.imshow(image)
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return _as_display_image(image)


def section3_grayscale_histogram(bgr):
    # Source: lab_6_histogram.ipynb (Drive folder "Lab 5"), cell 2
    # His lines:
    #     gray = cv2.imread('/content/flowers.jpg', 0)
    #     plt.hist(gray.ravel(), 256, (0, 256))
    #     plt.title('plt.hist')
    #     plt.show()
    # The histogram is a chart, not an image, so the same hist() call is
    # drawn into a matplotlib figure and returned as a picture for the panel.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    fig = Figure(figsize=(6.0, 3.4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.hist(gray.ravel(), 256, (0, 256))
    ax.set_title("plt.hist")
    ax.set_xlabel("pixel value")
    ax.set_ylabel("count")
    fig.tight_layout()
    canvas.draw()

    chart = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return _as_display_image(chart)


# =============================================================================
#
#   SECTION 4  -  LAB 6
#   Folder: "Lab 6"   Notebook: Lab 6.ipynb
#   Conversions: BGR to CMY / RGB (BGR) to CMYK / BGR to HSV
#
#   Same three conversions as Section 3, from his other copy of Lab 6.ipynb.
#   The CMY cell here splits B, G, R (Section 3's copy splits R, G, B) - that
#   split line is the only difference between the two notebooks.
# =============================================================================
def section4_bgr_to_cmy(bgr):
    # Source: Lab 6.ipynb (Drive folder "Lab 6"), cell 2
    # (heading "# **Convert BGR Image To CMY**")
    # His lines:
    #     image = image / 255
    #     B, G, R = cv2.split(image)
    #     C = 1 - R
    #     M = 1 - G
    #     Y = 1 - B
    #     cmy_image = cv2.merge([C,M,Y])
    #     cmy_image = (cmy_image * 255).astype(np.uint8)
    image = bgr / 255

    B, G, R = cv2.split(image)

    C = 1 - R
    M = 1 - G
    Y = 1 - B

    cmy_image = cv2.merge([C, M, Y])
    cmy_image = (cmy_image * 255).astype(np.uint8)
    return _as_display_image(cmy_image)


def section4_bgr_to_cmyk(bgr):
    # Source: Lab 6.ipynb (Drive folder "Lab 6"), cell 4
    # (heading "# **Convert RGB (BGR) Image To CMYK Image**")
    # Identical to Section 3's CMYK cell.
    #     rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    #     rgb_image = rgb_image / 255
    #     r, g, b = cv2.split(rgb_image)
    #     k = 1 - np.maximum(np.maximum(r,g),b)
    #     c = (1-r-k) / (1-k + 1e-10)
    #     m = (1-g-k) / (1-k + 1e-10)
    #     y = (1-b-k) / (1-k + 1e-10)
    #     cmyk_image = cv2.merge([c,m,y,k])
    #     cmyk_image = (cmyk_image * 255).astype(np.uint8)
    bgr_image = bgr
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    rgb_image = rgb_image / 255

    r, g, b = cv2.split(rgb_image)

    k = 1 - np.maximum(np.maximum(r, g), b)

    c = (1 - r - k) / (1 - k + 1e-10)
    m = (1 - g - k) / (1 - k + 1e-10)
    y = (1 - b - k) / (1 - k + 1e-10)

    cmyk_image = cv2.merge([c, m, y, k])

    cmyk_image = (cmyk_image * 255).astype(np.uint8)
    return _as_display_image(cmyk_image)


def section4_bgr_to_hsv(bgr):
    # Source: Lab 6.ipynb (Drive folder "Lab 6"), cell 6
    # Heading "# **Convert BGR To CMY**", code converts to HSV - as he left it.
    #     image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    #     plt.imshow(image)
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return _as_display_image(image)


# =============================================================================
# REGISTRY  -  the single list of what the app offers
# =============================================================================
# Section name -> lab folder, and the ordered (label, function) pairs.
# The sidebar, the selection highlight and the status line all read from here.
REGISTRY = {
    "Section 1": {
        "lab": "Lab 3",
        "conversions": [
            ("BGR to RGB", section1_bgr_to_rgb),
            ("RGB to Grayscale", section1_rgb_to_grayscale),
            ("Grayscale to Binary", section1_grayscale_to_binary),
        ],
    },
    "Section 2": {
        "lab": "Lab 4",
        "conversions": [
            ("Image Cropping", section2_image_cropping),
            ("Image Rescaling", section2_image_rescaling),
            ("Image Resizing (skimage)", section2_image_resizing),
            ("Image Quantization", section2_image_quantization),
        ],
    },
    "Section 3": {
        "lab": "Lab 5",
        "conversions": [
            ("BGR to CMY", section3_bgr_to_cmy),
            ("RGB (BGR) to CMYK", section3_bgr_to_cmyk),
            ("BGR to HSV", section3_bgr_to_hsv),
            ("Grayscale Histogram", section3_grayscale_histogram),
        ],
    },
    "Section 4": {
        "lab": "Lab 6",
        "conversions": [
            ("BGR to CMY", section4_bgr_to_cmy),
            ("RGB (BGR) to CMYK", section4_bgr_to_cmyk),
            ("BGR to HSV", section4_bgr_to_hsv),
        ],
    },
}


# =============================================================================
# UI  -  theme  (version 3)
# =============================================================================
COL_BG_TOP = "#041E1C"
COL_BG_BOTTOM = "#0B4F49"
COL_GOLD = "#D4AF37"
COL_GOLD_HOVER = "#E8C55B"
COL_GOLD_PRESSED = "#B8952C"
COL_TEXT = "#E6F2EF"
COL_MUTED = "#8FB8B2"
COL_SELECTED_TEXT = "#10302E"

GLASS_FILL = "rgba(255, 255, 255, 15)"
GLASS_FILL_HOVER = "rgba(255, 255, 255, 26)"
GLASS_BORDER = "rgba(255, 255, 255, 36)"
GLASS_BORDER_HOVER = "rgba(212, 175, 55, 140)"
GLOW = QColor(212, 175, 55)

# Layout numbers, kept together so the sidebar can be tuned in one place.
ROW_HEIGHT = 28
ROW_SPACING = 2
CARD_PAD_V = 5
CARD_GAP = 7

# One plain geometric glyph per conversion, drawn in gold beside the label.
# Only characters Windows fonts (Segoe UI / Segoe UI Symbol) always have.
ROW_ICONS = {
    "BGR to RGB": "\u25d0",                 # circle with left half black
    "RGB to Grayscale": "\u25d1",           # circle with right half black
    "Grayscale to Binary": "\u25d2",        # circle with lower half black
    "Image Cropping": "\u2702",             # scissors
    "Image Rescaling": "\u2922",            # north east arrow
    "Image Resizing (skimage)": "\u25a6",   # square with inner grid
    "Image Quantization": "\u25a4",         # square with horizontal fill
    "BGR to CMY": "\u25d3",                 # circle with upper half black
    "RGB (BGR) to CMYK": "\u2726",          # four pointed star
    "BGR to HSV": "\u25cd",                 # circle with vertical fill
    "Grayscale Histogram": "\u2b24",        # black large circle
}

STYLESHEET = f"""
QLabel#AppTitle {{
    color: #F3FBF9;
    font-size: 22px;
    font-weight: 600;
}}
QLabel#AppSubtitle {{
    color: {COL_MUTED};
    font-size: 12px;
}}
QLabel#ShortcutHint {{
    color: rgba(143, 184, 178, 170);
    font-size: 11px;
}}
QFrame#GlassCard {{
    background: {GLASS_FILL};
    border: 1px solid {GLASS_BORDER};
    border-radius: 16px;
}}
QFrame#GlassCard[hover="true"] {{
    background: {GLASS_FILL_HOVER};
    border: 1px solid {GLASS_BORDER_HOVER};
}}
QFrame#GlassPanel {{
    background: rgba(255, 255, 255, 10);
    border: 1px solid {GLASS_BORDER};
    border-radius: 16px;
}}
QLabel#CardTitle {{
    color: {COL_GOLD};
    font-size: 15px;
    font-weight: 600;
}}
QLabel#CardLab {{
    color: {COL_MUTED};
    font-size: 11px;
}}
QLabel#PanelCaption {{
    color: {COL_GOLD};
    font-size: 10px;
    font-weight: 600;
}}
QLabel#PanelHint {{
    color: rgba(143, 184, 178, 190);
    font-size: 11px;
}}
QPushButton#PrimaryButton {{
    background: {COL_GOLD};
    color: {COL_SELECTED_TEXT};
    border: none;
    border-radius: 10px;
    padding: 12px 26px;
    font-size: 14px;
    font-weight: 600;
}}
QPushButton#PrimaryButton:hover {{
    background: {COL_GOLD_HOVER};
}}
QPushButton#PrimaryButton:pressed {{
    background: {COL_GOLD_PRESSED};
}}
QPushButton#PrimaryButton:disabled {{
    background: rgba(255, 255, 255, 10);
    color: rgba(212, 175, 55, 125);
    border: 1px solid rgba(212, 175, 55, 80);
}}
QPushButton#ViewToggle {{
    background: rgba(255, 255, 255, 12);
    color: {COL_MUTED};
    border: 1px solid {GLASS_BORDER};
    border-radius: 12px;
    padding: 3px 12px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#ViewToggle:hover {{
    background: rgba(255, 255, 255, 28);
    color: {COL_TEXT};
}}
QPushButton#ViewToggle:checked {{
    background: {COL_GOLD};
    color: {COL_SELECTED_TEXT};
    border: 1px solid {COL_GOLD};
}}
QPushButton#SecondaryButton {{
    background: {COL_GOLD};
    color: {COL_SELECTED_TEXT};
    border: none;
    border-radius: 10px;
    padding: 11px 20px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#SecondaryButton:hover {{
    background: {COL_GOLD_HOVER};
}}
QPushButton#SecondaryButton:pressed {{
    background: {COL_GOLD_PRESSED};
}}
QFrame#StatusPill {{
    background: rgba(255, 255, 255, 12);
    border: 1px solid {GLASS_BORDER};
    border-radius: 20px;
}}
QLabel#StatusSelection {{
    color: {COL_GOLD};
    font-size: 12px;
    font-weight: 600;
}}
QLabel#StatusMessage {{
    color: {COL_MUTED};
    font-size: 12px;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 0px;
}}
QScrollBar::handle:vertical {{
    background: rgba(255, 255, 255, 46);
    border-radius: 4px;
    min-height: 40px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
"""


# =============================================================================
# UI  -  background
# =============================================================================
def paint_backdrop(painter, widget, phase):
    """Paint the midnight gradient, the drifting gold glow and the vignette.

    Shared by the window and the sidebar so the two surfaces stay seamless:
    every coordinate is mapped through the window, not the widget.
    """
    window = widget.window()
    offset_y = widget.mapTo(window, QPoint(0, 0)).y() if window else 0
    offset_x = widget.mapTo(window, QPoint(0, 0)).x() if window else 0
    total_h = window.height() if window else widget.height()
    total_w = window.width() if window else widget.width()

    rect = QRectF(0, 0, widget.width(), widget.height())

    base = QLinearGradient(0, -offset_y, 0, total_h - offset_y)
    base.setColorAt(0.0, QColor(COL_BG_TOP))
    base.setColorAt(1.0, QColor(COL_BG_BOTTOM))
    painter.fillRect(rect, base)

    # a soft gold glow that drifts a little on a ~20 second loop
    glow_x = total_w * (0.5 + 0.13 * math.sin(phase * 0.55)) - offset_x
    glow_y = total_h * (0.40 + 0.11 * math.sin(phase * 0.85 + 1.1)) - offset_y
    glow = QRadialGradient(QPointF(glow_x, glow_y), 500)
    glow.setColorAt(0.0, QColor(GLOW.red(), GLOW.green(), GLOW.blue(), 26))
    glow.setColorAt(0.55, QColor(GLOW.red(), GLOW.green(), GLOW.blue(), 9))
    glow.setColorAt(1.0, QColor(GLOW.red(), GLOW.green(), GLOW.blue(), 0))
    painter.fillRect(rect, glow)

    # near-black at the edges
    vignette = QRadialGradient(
        QPointF(total_w * 0.5 - offset_x, total_h * 0.5 - offset_y),
        max(total_w, total_h) * 0.78,
    )
    vignette.setColorAt(0.40, QColor(0, 0, 0, 0))
    vignette.setColorAt(1.0, QColor(0, 0, 0, 110))
    painter.fillRect(rect, vignette)


class AnimatedBackdrop(QWidget):
    """The window surface: the animated background every other widget sits on."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # about 30 frames a second

    def phase(self):
        return self._phase

    def _tick(self):
        self._phase += 0.02
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        paint_backdrop(painter, self, self._phase)
        painter.end()


class BackdropSurface(QWidget):
    """A transparent-looking child surface that continues the same backdrop."""

    def __init__(self, phase_source, parent=None):
        super().__init__(parent)
        self._phase_source = phase_source

    def paintEvent(self, event):
        phase = self._phase_source.phase() if self._phase_source else 0.0
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        paint_backdrop(painter, self, phase)
        painter.end()


def _add_soft_shadow(widget, blur=26, alpha=95, dy=6):
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(blur)
    shadow.setColor(QColor(0, 0, 0, alpha))
    shadow.setOffset(0, dy)
    widget.setGraphicsEffect(shadow)


def _slug(text):
    """Turn a conversion label into a safe file-name fragment."""
    cleaned = "".join(
        char if (char.isalnum() or char in " -_") else " " for char in text
    )
    return "_".join(cleaned.split()) or "result"


# =============================================================================
# UI  -  widgets
# =============================================================================
class GlassCard(QFrame):
    """A translucent card that lights up gold while the pointer is over it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("GlassCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._lit = False

    def enterEvent(self, event):
        self._set_lit(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        # moving onto a child row also sends a leave, so check where we are
        if not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
            self._set_lit(False)
        super().leaveEvent(event)

    def _set_lit(self, lit):
        if lit == self._lit:
            return
        self._lit = lit
        self.setProperty("hover", "true" if lit else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()


class ConversionRow(QWidget):
    """One conversion row: gold glyph, label, gold pill when selected."""

    clicked = pyqtSignal(object)
    double_clicked = pyqtSignal(object)

    def __init__(self, label, glyph, parent=None):
        super().__init__(parent)
        self.label = label
        self.glyph = glyph
        self._selected = False
        self._hover = False
        self.setFixedHeight(ROW_HEIGHT)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)

        self._text_font = QFont()
        self._text_font.setPixelSize(13)
        self._icon_font = QFont()
        self._icon_font.setPixelSize(13)

    def set_selected(self, selected):
        if selected != self._selected:
            self._selected = selected
            self.update()

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit(self)
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        box = QRectF(self.rect()).adjusted(0, 1, -1, -1)

        if self._selected:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(COL_GOLD))
            painter.drawRoundedRect(box, 8, 8)
        elif self._hover:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(212, 175, 55, 31))
            painter.drawRoundedRect(box, 8, 8)

        icon_colour = QColor(COL_SELECTED_TEXT if self._selected else COL_GOLD)
        text_colour = QColor(COL_SELECTED_TEXT if self._selected else COL_TEXT)

        painter.setFont(self._icon_font)
        painter.setPen(icon_colour)
        painter.drawText(
            QRectF(11, 0, 18, self.height()),
            Qt.AlignCenter,
            self.glyph,
        )

        painter.setFont(self._text_font)
        painter.setPen(text_colour)
        metrics = painter.fontMetrics()
        text_rect = QRectF(36, 0, max(10, self.width() - 46), self.height())
        text = metrics.elidedText(
            self.label, Qt.ElideRight, int(text_rect.width())
        )
        painter.drawText(
            text_rect,
            int(Qt.AlignLeft | Qt.AlignVCenter),
            text,
        )
        painter.end()


class CompareCanvas(QWidget):
    """Original and result in one surface, two ways.

    "side"   - the two pictures side by side, each fitted to its own half.
    "slider" - one picture behind the other, split by a draggable gold handle.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._before = None
        self._after = None
        self._split = 0.5
        self._after_opacity = 1.0
        self._dragging = False
        self._drop_hint = False
        self._mode = "side"
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.ArrowCursor)

        self._fade = QPropertyAnimation(self, b"afterOpacity", self)
        self._fade.setDuration(180)
        self._fade.setEasingCurve(QEasingCurve.OutCubic)

    # ------------------------------------------------------------- animation
    def get_after_opacity(self):
        return self._after_opacity

    def set_after_opacity(self, value):
        self._after_opacity = float(value)
        self.update()

    afterOpacity = pyqtProperty(float, get_after_opacity, set_after_opacity)

    # ------------------------------------------------------------------ state
    def set_before(self, qimage):
        self._before = QPixmap.fromImage(qimage) if qimage is not None else None
        self._after = None
        self._after_opacity = 1.0
        self._split = 0.5
        self.update()

    def set_after(self, qimage, animate=True):
        self._after = QPixmap.fromImage(qimage) if qimage is not None else None
        if self._after is None:
            self._after_opacity = 1.0
            self.update()
            return
        if animate:
            self._fade.stop()
            self._fade.setStartValue(0.0)
            self._fade.setEndValue(1.0)
            self._fade.start()
        else:
            self._after_opacity = 1.0
        self.update()

    def clear_after(self):
        self._after = None
        self._after_opacity = 1.0
        self.update()

    def split(self):
        return self._split

    def set_split(self, fraction):
        self._split = min(0.94, max(0.06, float(fraction)))
        self.update()

    def set_drop_hint(self, on):
        if on != self._drop_hint:
            self._drop_hint = on
            self.update()

    # ------------------------------------------------------------------- mode
    def mode(self):
        return self._mode

    def set_mode(self, mode):
        mode = "slider" if mode == "slider" else "side"
        if mode == self._mode:
            return
        self._mode = mode
        self._dragging = False
        self.setCursor(Qt.SplitHCursor if mode == "slider" else Qt.ArrowCursor)
        self.update()

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, event):
        if (
            self._mode == "slider"
            and event.button() == Qt.LeftButton
            and self._after is not None
        ):
            self._dragging = True
            self._move_split_to(event.pos().x())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._move_split_to(event.pos().x())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._dragging = False
        super().mouseReleaseEvent(event)

    def _move_split_to(self, x):
        content = self._content_rect()
        if content.width() <= 0:
            return
        self.set_split((x - content.left()) / content.width())

    # ---------------------------------------------------------------- painting
    def _content_rect(self):
        return QRectF(self.rect()).adjusted(16, 16, -16, -16)

    @staticmethod
    def _fit(rect, pixmap):
        if pixmap is None or pixmap.isNull():
            return QRectF(rect)
        scaled = pixmap.size().scaled(
            QSize(int(rect.width()), int(rect.height())), Qt.KeepAspectRatio
        )
        left = rect.left() + (rect.width() - scaled.width()) / 2.0
        top = rect.top() + (rect.height() - scaled.height()) / 2.0
        return QRectF(left, top, scaled.width(), scaled.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        outer = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(255, 255, 255, 30), 1))
        painter.setBrush(QColor(6, 26, 25, 150))
        painter.drawRoundedRect(outer, 14, 14)

        content = self._content_rect()

        if self._before is None:
            if not self._drop_hint:
                painter.setPen(QColor(COL_MUTED))
                font = QFont()
                font.setPixelSize(13)
                painter.setFont(font)
                painter.drawText(
                    content,
                    int(Qt.AlignCenter),
                    "Drop an image here\nor press Upload Image",
                )
        elif self._mode == "slider":
            self._paint_slider(painter, content)
        else:
            self._paint_side_by_side(painter, content)

        if self._drop_hint:
            painter.setPen(QPen(QColor(COL_GOLD), 2, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(content.adjusted(1, 1, -1, -1), 10, 10)

            font = QFont()
            font.setPixelSize(13)
            painter.setFont(font)
            text = "Drop to load this image"
            metrics = painter.fontMetrics()
            chip_w = metrics.horizontalAdvance(text) + 28
            chip = QRectF(
                content.center().x() - chip_w / 2.0,
                content.center().y() - 16,
                chip_w,
                32,
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(4, 30, 28, 205))
            painter.drawRoundedRect(chip, 16, 16)
            painter.setPen(QColor(COL_GOLD))
            painter.drawText(chip, int(Qt.AlignCenter), text)
        painter.end()

    def _paint_slider(self, painter, content):
        before_rect = self._fit(content, self._before)
        after_rect = self._fit(content, self._after)

        if self._after is None:
            painter.drawPixmap(before_rect, self._before, QRectF(self._before.rect()))
            self._paint_labels(painter, content)
            return

        painter.setOpacity(self._after_opacity)
        painter.drawPixmap(after_rect, self._after, QRectF(self._after.rect()))
        painter.setOpacity(1.0)

        split_x = content.left() + content.width() * self._split
        painter.save()
        painter.setClipRect(
            QRectF(content.left(), content.top(), split_x - content.left(),
                   content.height())
        )
        painter.drawPixmap(before_rect, self._before, QRectF(self._before.rect()))
        painter.restore()

        self._paint_divider(painter, content, split_x)
        self._paint_labels(painter, content)

    def _paint_side_by_side(self, painter, content):
        gap = 14.0
        half_width = (content.width() - gap) / 2.0
        left = QRectF(content.left(), content.top(), half_width, content.height())
        right = QRectF(
            left.right() + gap, content.top(), half_width, content.height()
        )

        before_rect = self._fit(left, self._before)
        painter.drawPixmap(before_rect, self._before, QRectF(self._before.rect()))
        self._paint_half_caption(painter, left, "BEFORE")

        if self._after is None:
            painter.setPen(QPen(QColor(255, 255, 255, 28), 1, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(right.adjusted(1, 1, -1, -1), 12, 12)
            painter.setPen(QColor(COL_MUTED))
            font = QFont()
            font.setPixelSize(12)
            painter.setFont(font)
            painter.drawText(
                right,
                int(Qt.AlignCenter),
                "Click a conversion on the left\nto see the result here",
            )
        else:
            painter.setOpacity(self._after_opacity)
            after_rect = self._fit(right, self._after)
            painter.drawPixmap(after_rect, self._after, QRectF(self._after.rect()))
            painter.setOpacity(1.0)
            self._paint_half_caption(painter, right, "AFTER")

        painter.setPen(QPen(QColor(212, 175, 55, 70), 1))
        centre_x = left.right() + gap / 2.0
        painter.drawLine(
            QPointF(centre_x, content.top() + 10),
            QPointF(centre_x, content.bottom() - 10),
        )

    def _paint_half_caption(self, painter, rect, text):
        font = QFont()
        font.setPixelSize(10)
        font.setWeight(QFont.DemiBold)
        font.setLetterSpacing(QFont.AbsoluteSpacing, 1.6)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 20
        chip = QRectF(rect.left() + 10, rect.top() + 10, width, 22)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(4, 30, 28, 185))
        painter.drawRoundedRect(chip, 11, 11)
        painter.setPen(QColor(COL_GOLD))
        painter.drawText(chip, int(Qt.AlignCenter), text)

    def _paint_divider(self, painter, content, split_x):
        painter.setPen(QPen(QColor(COL_GOLD), 2))
        painter.drawLine(
            QPointF(split_x, content.top()), QPointF(split_x, content.bottom())
        )

        handle_radius = 13
        centre = QPointF(split_x, content.center().y())
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(COL_GOLD))
        painter.drawEllipse(centre, handle_radius, handle_radius)

        font = QFont()
        font.setPixelSize(11)
        font.setWeight(QFont.Bold)
        painter.setFont(font)
        painter.setPen(QColor(COL_SELECTED_TEXT))
        painter.drawText(
            QRectF(centre.x() - 13, centre.y() - 13, 13, 26),
            int(Qt.AlignCenter),
            "\u2039",
        )
        painter.drawText(
            QRectF(centre.x(), centre.y() - 13, 13, 26),
            int(Qt.AlignCenter),
            "\u203a",
        )

    def _paint_labels(self, painter, content):
        font = QFont()
        font.setPixelSize(10)
        font.setWeight(QFont.DemiBold)
        font.setLetterSpacing(QFont.AbsoluteSpacing, 1.6)
        painter.setFont(font)

        for text, align_left in (("BEFORE", True), ("AFTER", False)):
            if text == "AFTER" and self._after is None:
                continue
            metrics = painter.fontMetrics()
            width = metrics.horizontalAdvance(text) + 20
            height = 22
            if align_left:
                chip = QRectF(content.left() + 12, content.top() + 12, width, height)
            else:
                chip = QRectF(
                    content.right() - 12 - width, content.top() + 12, width, height
                )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(4, 30, 28, 185))
            painter.drawRoundedRect(chip, 11, 11)
            painter.setPen(QColor(COL_GOLD))
            painter.drawText(chip, int(Qt.AlignCenter), text)


class ElidingLabel(QLabel):
    """A label that shortens its text with an ellipsis instead of clipping it."""

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self._full_text = ""
        self.setText(text)

    def setText(self, text):
        self._full_text = text
        self.setToolTip(text)
        self._apply_elision()

    def full_text(self):
        return self._full_text

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_elision()

    def _apply_elision(self):
        metrics = self.fontMetrics()
        available = max(0, self.width() - 4)
        QLabel.setText(
            self, metrics.elidedText(self._full_text, Qt.ElideRight, available)
        )


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Conversion Lab Viewer")
        self.resize(1200, 760)
        self.setMinimumSize(1000, 700)
        self.setAcceptDrops(True)

        self.image_path = None
        self.bgr_image = None
        self.result_image = None  # RGB uint8 array of the last conversion
        self.result_label = None
        self.selected = None  # (section name, label, function)
        self.rows = []

        self.backdrop = AnimatedBackdrop()
        self.backdrop.setObjectName("Root")
        self.setCentralWidget(self.backdrop)

        root = QVBoxLayout(self.backdrop)
        root.setContentsMargins(22, 14, 22, 12)
        root.setSpacing(12)

        root.addWidget(self._build_header())

        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(self._build_sidebar(), 0)
        body.addWidget(self._build_compare_panel(), 1)
        root.addLayout(body, 1)

        root.addWidget(self._build_status_pill())

        self.setStyleSheet(STYLESHEET)
        self._install_shortcuts()

        # Catch drags wherever they land in the window (a card, a row, the
        # canvas), not only on the window frame itself.
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._update_status_selection()

    # ---------------------------------------------------------------- header
    def _build_header(self):
        header = QWidget()
        column = QVBoxLayout(header)
        column.setContentsMargins(2, 0, 2, 0)
        column.setSpacing(0)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)

        titles = QVBoxLayout()
        titles.setSpacing(3)
        title = QLabel("Image Conversion Lab Viewer")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Lab 3 to Lab 6 - click any conversion to apply it")
        subtitle.setObjectName("AppSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        row.addLayout(titles)
        row.addStretch(1)

        hint = QLabel("Ctrl+O upload   Enter apply")
        hint.setObjectName("ShortcutHint")
        row.addWidget(hint, 0, Qt.AlignVCenter)
        row.addSpacing(6)

        self.upload_button = QPushButton("Upload Image")
        self.upload_button.setObjectName("SecondaryButton")
        self.upload_button.setCursor(Qt.PointingHandCursor)
        self.upload_button.setMinimumHeight(44)
        self.upload_button.setFocusPolicy(Qt.NoFocus)
        self.upload_button.clicked.connect(self.on_upload)

        self.download_button = QPushButton("Download New Image")
        self.download_button.setObjectName("PrimaryButton")
        self.download_button.setCursor(Qt.PointingHandCursor)
        self.download_button.setMinimumHeight(50)
        self.download_button.setFocusPolicy(Qt.NoFocus)
        self.download_button.setEnabled(False)
        self.download_button.setToolTip(
            "Click a conversion first, then save the result as PNG or JPG."
        )
        self.download_button.clicked.connect(self.on_download)

        buttons = QHBoxLayout()
        buttons.setSpacing(12)
        buttons.addWidget(self.upload_button, 0, Qt.AlignVCenter)
        buttons.addWidget(self.download_button, 0, Qt.AlignVCenter)
        row.addLayout(buttons)

        column.addLayout(row)
        column.addSpacing(12)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet(
            "background: rgba(212, 175, 55, 150); border: none;"
        )
        column.addWidget(divider)
        return header

    # ---------------------------------------------------------------- sidebar
    def _build_sidebar(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(290)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.viewport().setAutoFillBackground(False)

        holder = BackdropSurface(self.backdrop)
        holder.setObjectName("SidebarHolder")
        column = QVBoxLayout(holder)
        column.setContentsMargins(14, 4, 14, 10)
        column.setSpacing(CARD_GAP)

        for section_name, section in REGISTRY.items():
            column.addWidget(self._build_card(section_name, section))
        column.addStretch(1)

        scroll.setWidget(holder)
        return scroll

    def _build_card(self, section_name, section):
        card = GlassCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(9, CARD_PAD_V, 9, CARD_PAD_V)
        layout.setSpacing(ROW_SPACING)

        header = QHBoxLayout()
        header.setContentsMargins(12, 0, 12, 4)
        header.setSpacing(6)
        title = QLabel(section_name)
        title.setObjectName("CardTitle")
        lab = QLabel(section["lab"])
        lab.setObjectName("CardLab")
        lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(lab, 0, Qt.AlignBottom)
        layout.addLayout(header)

        for label, func in section["conversions"]:
            row = ConversionRow(label, ROW_ICONS.get(label, "\u25cf"))
            row.section_name = section_name
            row.conversion_label = label
            row.conversion_func = func
            # One click selects and applies straight away; a double click
            # just applies again.
            row.clicked.connect(self._apply_row)
            row.double_clicked.connect(self._apply_row)
            self.rows.append(row)
            layout.addWidget(row)

        _add_soft_shadow(card)
        return card

    # ----------------------------------------------------------- compare panel
    def _build_compare_panel(self):
        panel = QFrame()
        panel.setObjectName("GlassPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.setContentsMargins(2, 0, 2, 0)
        caption = QLabel("LIVE COMPARISON")
        caption.setObjectName("PanelCaption")
        caption_font = QFont("Segoe UI")
        caption_font.setPixelSize(10)
        caption_font.setWeight(QFont.DemiBold)
        caption_font.setLetterSpacing(QFont.AbsoluteSpacing, 1.8)
        caption.setFont(caption_font)
        top.addWidget(caption)
        top.addStretch(1)

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        toggles = QHBoxLayout()
        toggles.setContentsMargins(0, 0, 0, 0)
        toggles.setSpacing(6)
        self.side_button = self._make_view_button("Side by side", "side")
        self.slider_button = self._make_view_button("Slider", "slider")
        self.side_button.setChecked(True)
        toggles.addWidget(self.side_button)
        toggles.addWidget(self.slider_button)
        top.addLayout(toggles)
        top.addSpacing(6)

        self.view_hint = QLabel("original next to result")
        self.view_hint.setObjectName("PanelHint")
        top.addWidget(self.view_hint)
        layout.addLayout(top)

        self.canvas = CompareCanvas()
        layout.addWidget(self.canvas, 1)
        return panel

    # ------------------------------------------------------------- view switch
    def _make_view_button(self, text, mode):
        button = QPushButton(text)
        button.setObjectName("ViewToggle")
        button.setCheckable(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setFocusPolicy(Qt.NoFocus)
        button.setFixedHeight(24)
        button.clicked.connect(lambda: self._set_view(mode))
        self.view_group.addButton(button)
        return button

    def _set_view(self, mode):
        self.canvas.set_mode(mode)
        if mode == "slider":
            self.view_hint.setText("drag the gold handle")
        else:
            self.view_hint.setText("original next to result")

    # ------------------------------------------------------------ status pill
    def _build_status_pill(self):
        pill = QFrame()
        pill.setObjectName("StatusPill")
        pill.setFixedHeight(40)

        layout = QHBoxLayout(pill)
        layout.setContentsMargins(20, 4, 20, 4)
        layout.setSpacing(14)

        self.selection_label = ElidingLabel("")
        self.selection_label.setObjectName("StatusSelection")
        self.selection_label.setMinimumWidth(240)

        divider = QLabel("|")
        divider.setObjectName("StatusMessage")

        self.message_label = ElidingLabel(
            "Drop an image on the window, or press Upload Image."
        )
        self.message_label.setObjectName("StatusMessage")
        self.message_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        layout.addWidget(self.selection_label, 0)
        layout.addWidget(divider, 0)
        layout.addWidget(self.message_label, 1)
        return pill

    # -------------------------------------------------------------- shortcuts
    def _install_shortcuts(self):
        self.shortcut_upload = QShortcut(QKeySequence("Ctrl+O"), self)
        self.shortcut_upload.setContext(Qt.WindowShortcut)
        self.shortcut_upload.activated.connect(self.on_upload)

        self.shortcut_apply = QShortcut(QKeySequence("Return"), self)
        self.shortcut_apply.setContext(Qt.WindowShortcut)
        self.shortcut_apply.activated.connect(self.on_apply)

        self.shortcut_apply2 = QShortcut(QKeySequence("Enter"), self)
        self.shortcut_apply2.setContext(Qt.WindowShortcut)
        self.shortcut_apply2.activated.connect(self.on_apply)

    # ---------------------------------------------------------- drag and drop
    def eventFilter(self, watched, event):
        if isinstance(watched, QWidget) and (
            watched is self or self.isAncestorOf(watched)
        ):
            kind = event.type()
            if kind in (QEvent.DragEnter, QEvent.DragMove):
                if self._image_path_from_mime(event.mimeData()):
                    event.acceptProposedAction()
                    self.canvas.set_drop_hint(True)
                    return True
                return False
            if kind == QEvent.DragLeave:
                self.canvas.set_drop_hint(False)
                return False
            if kind == QEvent.Drop:
                self.dropEvent(event)
                return True
        return super().eventFilter(watched, event)

    @staticmethod
    def _image_path_from_mime(mime):
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if os.path.splitext(path)[1].lower() in (
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"
            ):
                return path
        return None

    def dragEnterEvent(self, event):
        if self._image_path_from_mime(event.mimeData()):
            event.acceptProposedAction()
            self.canvas.set_drop_hint(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._image_path_from_mime(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.canvas.set_drop_hint(False)

    def dropEvent(self, event):
        self.canvas.set_drop_hint(False)
        path = self._image_path_from_mime(event.mimeData())
        if not path:
            event.ignore()
            return
        event.acceptProposedAction()
        self.load_image(path)

    # ------------------------------------------------------------------ state
    def _select_row(self, row):
        self.selected = (row.section_name, row.conversion_label, row.conversion_func)
        for candidate in self.rows:
            candidate.set_selected(candidate is row)
        self._update_status_selection()

    def _update_status_selection(self):
        if self.selected is None:
            self.selection_label.setText("No conversion selected")
            self.selection_label.setStyleSheet("color: %s;" % COL_MUTED)
        else:
            section_name, label, _ = self.selected
            self.selection_label.setText("%s / %s" % (section_name, label))
            self.selection_label.setStyleSheet("color: %s;" % COL_GOLD)

    def _set_message(self, text, tone="normal"):
        colour = COL_MUTED if tone in ("normal", "good") else "#F2A8A0"
        self.message_label.setText(text)
        self.message_label.setStyleSheet("color: %s;" % colour)

    # ---------------------------------------------------------------- actions
    def on_upload(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose an image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*.*)",
        )
        if not path:
            return
        self.load_image(path)

    def load_image(self, path):
        """Load one file with OpenCV and show it as the BEFORE image."""
        try:
            # np.fromfile + imdecode so non-English file names also load on Windows
            data = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            self.bgr_image = _to_bgr(image)
        except Exception:
            self.bgr_image = None
            self.image_path = None
            self.canvas.set_before(None)
            self._set_message(
                "That file could not be opened as an image. Try a JPG or PNG file.",
                "bad",
            )
            return False

        self.image_path = path
        self.result_image = None
        self.result_label = None
        self.download_button.setEnabled(False)
        height, width = self.bgr_image.shape[:2]
        self.canvas.set_before(
            self._to_qimage(cv2.cvtColor(self.bgr_image, cv2.COLOR_BGR2RGB))
        )
        self._set_message(
            "Loaded %s (%d x %d). Click a conversion on the left to apply it."
            % (os.path.basename(path), width, height),
            "good",
        )
        return True

    def on_apply(self):
        if self.selected is None:
            self._set_message(
                "Click a conversion on the left first, then press Enter.",
                "bad",
            )
            return
        self._apply_row(None)

    def _apply_row(self, row):
        if row is not None:
            self._select_row(row)

        if self.selected is None:
            return

        section_name, label, func = self.selected

        if self.bgr_image is None:
            self._set_message(
                "No image loaded yet - drop one on the window or press Upload Image.",
                "bad",
            )
            return

        try:
            result = func(self.bgr_image.copy())
            if result is None or getattr(result, "size", 0) == 0:
                raise ValueError("the conversion returned an empty image")
            qimage = self._to_qimage(result)
        except Exception as error:
            self.canvas.clear_after()
            self.result_image = None
            self.result_label = None
            self.download_button.setEnabled(False)
            detail = str(error).strip() or "unknown error"
            self._set_message("Could not apply %s: %s" % (label, detail), "bad")
            return

        self.result_image = result
        self.result_label = label
        self.download_button.setEnabled(True)
        self.canvas.set_after(qimage, animate=True)
        height, width = result.shape[:2]
        self._set_message(
            "%s applied - result is %d x %d. Press Download New Image to save it."
            % (label, width, height),
            "good",
        )

    # -------------------------------------------------------------- download
    def on_download(self):
        if self.result_image is None:
            self._set_message(
                "Nothing to save yet - click a conversion on the left first.",
                "bad",
            )
            return

        stem = os.path.splitext(os.path.basename(self.image_path or "image"))[0]
        suggested = "%s_%s.png" % (stem, _slug(self.result_label or "result"))
        start_dir = os.path.dirname(self.image_path or "")
        if start_dir:
            suggested = os.path.join(start_dir, suggested)

        path, chosen = QFileDialog.getSaveFileName(
            self,
            "Save the converted image",
            suggested,
            "PNG image (*.png);;JPEG image (*.jpg *.jpeg);;All files (*.*)",
        )
        if not path:
            self._set_message("Save cancelled - nothing was written.")
            return

        extension = os.path.splitext(path)[1].lower()
        if extension not in (
            ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"
        ):
            extension = ".jpg" if "JPEG" in chosen else ".png"
            path = path + extension

        try:
            self._write_image(self.result_image, path, extension)
        except Exception as error:
            detail = str(error).strip() or "unknown error"
            self._set_message("Could not save the image: %s" % detail, "bad")
            return

        self._set_message("Saved %s" % os.path.basename(path), "good")

    @staticmethod
    def _write_image(rgb_array, path, extension):
        """Write an RGB uint8 array to disk.

        imencode + np.tofile instead of cv2.imwrite, because imwrite cannot
        write to a path with non-English characters on Windows.  imencode
        gives us the bytes, Python writes them, so the path is just a path.
        """
        array = _as_display_image(rgb_array)
        bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        if extension in (".jpg", ".jpeg"):
            ok, buffer = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            )
        else:
            ok, buffer = cv2.imencode(extension, bgr)
        if not ok:
            raise ValueError("OpenCV could not encode this image")
        buffer.tofile(path)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            raise ValueError("the file was not written")

    @staticmethod
    def _to_qimage(rgb_array):
        arr = np.ascontiguousarray(rgb_array)
        height, width = arr.shape[:2]
        image = QImage(arr.data, width, height, 3 * width, QImage.Format_RGB888)
        return image.copy()


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("Image Conversion Lab Viewer")
    app.setFont(QFont("Segoe UI", 10))

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
