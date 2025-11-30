import os
from pathlib import Path

import cv2 as cv
import numpy as np


def _normalize_image(img: np.ndarray) -> np.ndarray:
    return cv.normalize(img, img, alpha=0, beta=255, norm_type=cv.NORM_MINMAX, dtype=cv.CV_8UC1)


def preprocess(fp: Path, dst: Path) -> None:
    """Preprocess an image for OCR.

    See https://stackoverflow.com/a/44752405

    Args:
        fp: Path to the image file.
        dst: Path to the output file.
    """
    # load the image as grayscale
    img = cv.imread(os.fspath(fp), cv.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image from {fp}")

    # split the image into its color planes
    result_planes = []
    for plane in cv.split(img):
        # dilate and blur to remove text and get just the background
        dilated_img = cv.dilate(plane, np.ones((7, 7), np.uint8))
        bg_img = cv.medianBlur(dilated_img, 21)
        # calculate difference between original image and background, leaving only text
        diff_img = 255 - cv.absdiff(plane, bg_img)
        # normalize to use full dynamic range 0-255
        norm_img = _normalize_image(diff_img)
        result_planes.append(norm_img)

    # merge the color planes back together
    result = cv.merge(result_planes)

    # remove any remaining noise using Otsu's binarization and normalize again
    _, result_thresh = cv.threshold(result, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    result_thresh_norm = _normalize_image(result_thresh)

    outpath = dst / fp.name
    cv.imwrite(os.fspath(outpath), result_thresh_norm)
