"""
features.py
Helpers to extract HOG features from images; used by main.py and train_eval.py
"""
from skimage.feature import hog
from skimage.transform import resize
import numpy as np

def image_to_hog(image, resize_shape=(64,64), orientations=9,
                 pixels_per_cell=(8,8), cells_per_block=(2,2)):
    """
    Convert a 2D grayscale image array to an HOG feature vector.
    image: 2D numpy array (grayscale). For Olivetti faces, size is 64x64 already.
    Returns: feature vector (1D numpy array).
    """
    if resize_shape is not None:
        image = resize(image, resize_shape, anti_aliasing=True)
    features = hog(image,
                   orientations=orientations,
                   pixels_per_cell=pixels_per_cell,
                   cells_per_block=cells_per_block,
                   block_norm='L2-Hys',
                   visualize=False,
                   feature_vector=True)
    return np.asarray(features)
