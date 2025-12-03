import numpy as np

def quantization_matrix(quality: int) -> np.ndarray:
    """
    Generates the quantization matrix based on the quality factor.

    Parameters
    ----------
    quality : int
        The quality factor for quantization (1-100).

    Returns
    -------
    np.ndarray
        The quantization matrix.
    """

    base_matrix = np.array([
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99]
    ])
    scale = 50 / quality
    return (base_matrix * scale).astype(np.int32)

def quantize(block: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    """
    Quantizes the input block using the given quantization matrix.

    Parameters
    ----------
    block : np.ndarray
        The input block to be quantized.
    q_matrix : np.ndarray
        The quantization matrix.

    Returns
    -------
    np.ndarray
        The quantized block.
    """
    return np.round(block / q_matrix).astype(np.int32)

def dequantize(block: np.ndarray, q_matrix: np.ndarray) -> np.ndarray:
    """
    Dequantizes the input block using the given quantization matrix.

    Parameters
    ----------
    block : np.ndarray
        The input block to be dequantized.
    q_matrix : np.ndarray
        The quantization matrix.

    Returns
    -------
    np.ndarray
        The dequantized block.
    """
    return (block * q_matrix).astype(np.float32)
