import os
from pathlib import Path

import cv2 as cv
import numpy as np


def preprocess(fp: Path, dst: Path) -> None:
    img = cv.imread(os.fspath(fp), cv.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image from {fp}")

    result_planes = []
    for plane in cv.split(img):
        dilated_img = cv.dilate(plane, np.ones((7, 7), np.uint8))
        bg_img = cv.medianBlur(dilated_img, 21)
        diff_img = 255 - cv.absdiff(plane, bg_img)
        norm_img = cv.normalize(
            diff_img,
            diff_img,
            alpha=0,
            beta=255,
            norm_type=cv.NORM_MINMAX,
            dtype=cv.CV_8UC1,
        )
        result_planes.append(norm_img)

    result = cv.merge(result_planes)
    _, result_thresh = cv.threshold(result, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    result_thresh_norm = cv.normalize(
        result_thresh,
        result_thresh,
        alpha=0,
        beta=255,
        norm_type=cv.NORM_MINMAX,
        dtype=cv.CV_8UC1,
    )

    outpath = dst / fp.name
    cv.imwrite(os.fspath(outpath), result_thresh_norm)
