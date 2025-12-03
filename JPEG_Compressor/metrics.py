import numpy as np

def compute_rmse(original_image, reconstructed_image):
    """
    Compute the RMSE between the original and reconstructed image.

    Parameters
    ----------
    original_image : ndarray
        The original image.
    reconstructed_image : ndarray
        The reconstructed image.

    Returns
    -------
    rmse : float
        The RMSE value.
    """
    diff = original_image.astype(float) - reconstructed_image.astype(float)
    mse = np.mean(np.square(diff))
    rmse = np.sqrt(mse)
    return rmse

def compute_bpp(compressed_size, image_shape):
    """
    Compute the bits per pixel (BPP) for the compressed image.

    Parameters
    ----------
    compressed_size : int
        The size of the compressed image in bits.
    image_shape : tuple
        The shape of the original image (height, width, channels).

    Returns
    -------
    bpp : float
        The bits per pixel (BPP) value.
    """
    height, width, channels = image_shape
    bpp = (compressed_size) / (height * width * channels)
    return bpp