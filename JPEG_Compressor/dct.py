import numpy as np
import cv2

def apply_dct(block: np.ndarray) -> np.ndarray:
    """
    Applies the Discrete Cosine Transform (DCT) to a block.

    Parameters
    ----------
    block : np.ndarray
        The input block of shape (N, N).

    Returns
    -------
    np.ndarray
        The DCT-transformed block.
    """

    return cv2.dct(block.astype(np.float32))

def apply_idct(block: np.ndarray) -> np.ndarray:
    """
    Applies the Inverse Discrete Cosine Transform (IDCT) to a block.

    Parameters
    ----------
    block : np.ndarray
        The input block of shape (N, N).

    Returns
    -------
    np.ndarray
        The IDCT-transformed block.
    """
    return cv2.idct(block.astype(np.float32))
