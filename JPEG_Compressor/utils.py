import numpy as np
import pickle
import cv2
import os
import numpy as np

def generate_zigzag_indices(block_size:int = 8) -> np.ndarray:
    """
    Generates indices in zigzag order for a given block size.

    Parameters
    ----------
    block_size : int, optional
        DESCRIPTION. The default is 8.

    Returns
    -------
    indices : np.ndarray
        DESCRIPTION. Array of indices in zigzag order
    """
    indices = np.empty((block_size**2, 2), dtype=np.int32)
    i, j = 0, 0
    for idx in range(block_size**2):
        indices[idx] = (i, j)
        if (i + j) % 2 == 0:
            if j == block_size - 1:
                i += 1
                continue
            if i > 0:
                i -= 1
            j+= 1
        else:
            if i == block_size - 1:
                j += 1
                continue
            if j > 0:
                j -= 1
            i += 1
    return indices

zigzag_indices = generate_zigzag_indices()

def divide_into_blocks(img: np.ndarray, block_size: int = 8) -> list[np.ndarray]:
    """
    Divides the input image into non-overlapping blocks of a given size, 
    padding with zeros if necessary to make dimensions divisible by block_size.

    Parameters
    ----------
    img : np.ndarray
        Image to be divided into blocks.
    block_size : int, optional
        The size of each block. Default is 8.

    Returns
    -------
    blocks : list
        List of 2D numpy arrays, each representing a block of size (block_size, block_size).
    """
    height, width = img.shape

    pad_height = (block_size - height % block_size) % block_size
    pad_width = (block_size - width % block_size) % block_size

    padded_img = np.pad(img, ((0, pad_height), (0, pad_width)), mode='constant', constant_values=0)
    
    new_height, new_width = padded_img.shape
    
    blocks = [
        padded_img[i:i + block_size, j:j + block_size]
        for i in range(0, new_height, block_size)
        for j in range(0, new_width, block_size)
    ]
    
    return blocks

def merge_blocks(blocks, width, height, block_size=8) -> np.ndarray:
    """
    Merges a list of blocks into a single image of specified dimensions.

    Parameters
    ----------
    blocks : list
        List of 2D numpy arrays, each representing a block of size (block_size, block_size).
    width : int
        The original width of the image (before padding).
    height : int
        The original height of the image (before padding).
    block_size : int, optional
        The size of each block. Default is 8.

    Returns
    -------
    img : np.ndarray
        The reconstructed image with dimensions (height, width).
    """
    num_blocks_y = (height + block_size - 1) // block_size
    num_blocks_x = (width + block_size - 1) // block_size

    padded_img = np.zeros((num_blocks_y * block_size, num_blocks_x * block_size), dtype=blocks[0].dtype)

    idx = 0
    for i in range(num_blocks_y):
        for j in range(num_blocks_x):
            padded_img[i * block_size: (i + 1) * block_size, j * block_size: (j + 1) * block_size] = blocks[idx]
            idx += 1

    img = padded_img[:height, :width]
    
    return img

def zigzag_order(matrix: np.ndarray) -> list:
    """
    Converts a 2D numpy array to a 1D list by traversing it in zigzag order.
    
    Parameters
    ----------
    matrix : np.ndarray
        DESCRIPTION. 2D numpy array

    Returns
    -------
    zigzagged_array : list
        DESCRIPTION. List of elements in zigzag order
    """
    return [matrix[i, j] for i, j in zigzag_indices]

def inverse_zigzag_order(zigzagged_array: list, block_size: int = 8) -> np.ndarray:
    """
    Converts a 1D list of elements in zigzag order to a 2D numpy array.
    
    Parameters
    ----------
    zigzagged_array : list
        DESCRIPTION. List of elements in zigzag order
    block_size : int, optional
        DESCRIPTION. The default is 8.

    Returns
    -------
    matrix : np.ndarray
        DESCRIPTION. 2D numpy array
    """

    matrix = np.zeros((block_size, block_size), dtype=np.float32)
    for index, (i, j) in enumerate(zigzag_indices):
        matrix[i, j] = zigzagged_array[index]
    return matrix


def write_encoded_data_to_file(encoded_data: dict, filename: str):
    """
    Serializes the encoded data into bytes and writes it to a file.
    
    Parameters
    ----------
    encoded_data : dict
        DESCRIPTION. The dictionary containing the encoded image data.
    filename : str
        DESCRIPTION. The name of the file to save the serialized data.
    """
    try:
        with open(filename, 'wb') as file:
            pickle.dump(encoded_data, file)
        print(f"Encoded data successfully written to {filename}.")
    except Exception as e:
        print(f"An error occurred while writing encoded data to the file: {e}")


def read_encoded_data_from_file(filename: str) -> dict:
    """
    Reads encoded data from a file and deserializes it into a dictionary.
    
    Parameters
    ----------
    filename : str
        DESCRIPTION. The name of the file containing the serialized encoded data.
    
    Returns
    -------
        dict: The deserialized encoded data.
    """
    try:
        with open(filename, 'rb') as file:
            encoded_data = pickle.load(file)
        print(f"Encoded data successfully read from {filename}.")
        return encoded_data
    except FileNotFoundError:
        print(f"File not found: {filename}")
        return None
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return None


def load_images(directory, resize_shape=None):
    """
    Load images from a directory.

    Parameters
    ----------
    directory : str
        Path to the directory containing images.
    resize_shape : tuple, optional
        Resize all images to this shape (height, width). Defaults to None.

    Returns
    -------
    images : list
        List of images as numpy arrays.
    """
    images = []
    for file in os.listdir(directory):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.pgm')):
            img = cv2.imread(os.path.join(directory, file))
            if img is not None:
                if resize_shape:
                    img = cv2.resize(img, resize_shape)
                images.append(img)
    return images