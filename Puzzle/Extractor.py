import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

from Img.GreenScreen import remove_background
from Img.filters import export_contours


PREPROCESS_DEBUG_MODE = 0


def show_image(img, ind=None, name="image", show=True):
    plt.axis("off")
    plt.imshow(img)
    if show:
        plt.show()


def show_contours(contours, img_ref):
    white_img = np.zeros(img_ref.shape)
    cv2.drawContours(white_img, contours, -1, (255, 0, 0), 1, maxLevel=1)
    show_image(white_img)
    cv2.imwrite(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "cont.png"), white_img)


class Extractor:
    def __init__(self, path, viewer=None, green_screen=False, factor=0.84):
        self.path = path
        self.img = cv2.imread(self.path, cv2.IMREAD_COLOR)
        if green_screen:
            self.img = cv2.medianBlur(self.img, 5)
            div_factor = 1 / (self.img.shape[1] / 640)
            print(self.img.shape)
            print("Resizing with factor", div_factor)
            self.img = cv2.resize(self.img, (0, 0), fx=div_factor, fy=div_factor)
            cv2.imwrite(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "resized.png"), self.img)
            remove_background(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "resized.png"), factor=factor)
            self.img_bw = cv2.imread(
                os.path.join(os.environ["ZOLVER_TEMP_DIR"], "green_background_removed.png"), cv2.IMREAD_GRAYSCALE
            )
        else:
            self.img_bw = cv2.imread(self.path, cv2.IMREAD_GRAYSCALE)
        self.viewer = viewer
        self.green_ = green_screen
        self.kernel_ = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def log(self, *args):
        print(" ".join(map(str, args)))
        if self.viewer:
            self.viewer.addLog(args)

    def extract(self):
        kernel = np.ones((3, 3), np.uint8)

        cv2.imwrite(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "binarized.png"), self.img_bw)
        if self.viewer is not None:
            self.viewer.addImage("Binarized", os.path.join(os.environ["ZOLVER_TEMP_DIR"], "binarized.png"))

        def fill_holes():
            contour, _ = cv2.findContours(
                self.img_bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            for single_contour in contour:
                cv2.drawContours(self.img_bw, [single_contour], 0, 255, -1)

        def generated_preprocesing():
            ret, self.img_bw = cv2.threshold(
                self.img_bw, 254, 255, cv2.THRESH_BINARY_INV
            )
            cv2.imwrite(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "otsu_binarized.png"), self.img_bw)
            self.img_bw = cv2.morphologyEx(self.img_bw, cv2.MORPH_CLOSE, kernel)
            self.img_bw = cv2.morphologyEx(self.img_bw, cv2.MORPH_OPEN, kernel)

        def real_preprocessing():
            self.img_bw = cv2.morphologyEx(self.img_bw, cv2.MORPH_CLOSE, kernel)
            self.img_bw = cv2.morphologyEx(self.img_bw, cv2.MORPH_OPEN, kernel)

        if not self.green_:
            generated_preprocesing()
        else:
            real_preprocessing()
        
        if PREPROCESS_DEBUG_MODE == 1:
            show_image(self.img_bw)

        if not self.green_:
            fill_holes()

        if PREPROCESS_DEBUG_MODE == 1:
            show_image(self.img_bw)

        cv2.imwrite(os.path.join(os.environ["ZOLVER_TEMP_DIR"], "binarized_treshold_filled.png"), self.img_bw)
        if self.viewer is not None:
            self.viewer.addImage(
                "Binarized treshold", os.path.join(os.environ["ZOLVER_TEMP_DIR"], "binarized_treshold_filled.png")
            )

        contours, hier = cv2.findContours(
            self.img_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        self.log("Found nb pieces: " + str(len(contours)))

        nb_pieces = None

        if len(sys.argv) < 0:
            nb_pieces = int(sys.argv[2])
            contours = sorted(
                np.array(contours), key=lambda x: x.shape[0], reverse=True
            )[:nb_pieces]
            self.log("Found nb pieces after manual setting: " + str(len(contours)))
        else:
            contours = sorted(contours, key=lambda x: x.shape[0], reverse=True)
            max_contour = contours[1].shape[0]
            contours = [element for element in contours if element.shape[0] > max_contour / 3]
            self.log("Found nb pieces after removing bad ones: " + str(len(contours)))

        if PREPROCESS_DEBUG_MODE == 1:
            show_contours(contours, self.img_bw)

        self.log(">>> START contour/corner detection")
        puzzle_pieces = export_contours(
            self.img,
            self.img_bw,
            contours,
            os.path.join(os.environ["ZOLVER_TEMP_DIR"], "contours.png"),
            5,
            viewer=self.viewer,
            green=self.green_,
        )
        if puzzle_pieces is None:
            return None
        return puzzle_pieces
