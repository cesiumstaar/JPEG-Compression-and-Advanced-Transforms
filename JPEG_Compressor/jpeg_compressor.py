import cv2
import numpy as np
from dct import apply_dct, apply_idct
from quantization import quantize, dequantize, quantization_matrix
from huffman import huffman_encode, huffman_decode, run_length_encode, run_length_decode, serialize_huffman_table, deserialize_huffman_table
from utils import *

def calculate_file_size(triples: list[tuple[int, int, str]], dc_encoded : list[str], first_dc: int, quality_factor: int, width: int, height: int, ac_huffman_codes: dict[str, int], dc_huffman_codes: dict[str, int]) -> int:
    """
    Calculate the size of the encoded file in bits.

    Parameters
    ----------
    triples : list
        A list of tuples (run length, code length, Huffman code) for each run of non-zero coefficients.
    dc_encoded : list
        A list of encoded DC coefficients.
    first_dc : int
        The first DC coefficient.
    quality_factor : int
        The quality factor for quantization.
    width : int
        The width of the image.
    height : int
        The height of the image.
    ac_huffman_codes : dict
        A dictionary mapping AC coefficients to their Huffman codes.
    dc_huffman_codes : dict
        A dictionary mapping DC coefficients to their Huffman codes.

    Returns
    -------
    int
        The size of the encoded file in bits.
    """
    header_size = 0
    header_size += 32  # width
    header_size += 32  # height
    header_size += 8   # color_mode
    header_size += 8   # quality_factor
    header_size += len(serialize_huffman_table(dc_huffman_codes))  # dc_huffman_table
    header_size += len(serialize_huffman_table(ac_huffman_codes))  # ac_huffman_table

    dc_size = 0
    for diff in dc_encoded:
        dc_size += len(diff)

    ac_size = 0
    for _, size, code in triples:
        ac_size += size
        ac_size += 4
        ac_size += len(code)

    return header_size + dc_size + ac_size
    
def encode_image(img: np.ndarray, quality: int = 50, color_mode: str = "grayscale") -> dict:
    """
    Encode an image using JPEG compression.

    Parameters
    ----------
    img : np.ndarray
        The input image to be encoded.
    quality : int, optional
        The quality factor for quantization (1-100). Default is 50.
    color_mode : str, optional
        Specifies "grayscale" or "color" to indicate encoding mode. Default is "grayscale".

    Returns
    -------
    dict
        A dictionary containing the encoded image data.
    """
    img = img.astype(np.float32) - 128
    height, width = img.shape
    blocks = divide_into_blocks(img)
    dc_coefficients = []
    ac_coefficients = []
    q_matrix = quantization_matrix(quality)
    
    for block in blocks:
        dct_block = apply_dct(block)
        quantized_block = quantize(dct_block, q_matrix)
        
        dc_coefficients.append(quantized_block[0, 0])
        ac_coefficients.extend(zigzag_order(quantized_block)[1:])
    
    ac_symbol_to_code, ac_code_to_symbol = huffman_encode(ac_coefficients)
    ac_encoded = run_length_encode(ac_coefficients, ac_symbol_to_code)

    first_dc = int(dc_coefficients[0])
    dc_diff = np.diff(dc_coefficients)
    dc_symbol_to_code, dc_code_to_symbol = huffman_encode(dc_diff)
    dc_encoded = [dc_symbol_to_code[diff] for diff in dc_diff]

    file_size = calculate_file_size(ac_encoded, dc_encoded, first_dc, quality, width, height, ac_code_to_symbol, dc_code_to_symbol)
    
    encoded_data = {
        "header": {
            "file_size": file_size,
            "image_dimensions": (width, height),
            "color": color_mode,
            "quality_factor": quality,
            "huffman_tables": {
                "dc": serialize_huffman_table(dc_code_to_symbol),
                "ac": serialize_huffman_table(ac_code_to_symbol)
            }
        },
        "data": {
            "first_dc": first_dc,
            "dc_diffs_encoded": dc_encoded,
            "ac_encoded": ac_encoded
        }
    }   
    return encoded_data

def encode_color_image(img: np.ndarray, quality: int = 50) -> dict:
    """
    Encode a color image using JPEG compression.

    Parameters
    ----------
    img : np.ndarray
        The input color image to be encoded.
    quality : int, optional
        The quality factor for quantization (1-100). Default is 50.

    Returns 
    -------
    dict
        A dictionary containing the encoded color image data.
    """
    
    img_ycbcr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y, Cb, Cr = cv2.split(img_ycbcr)

    Cb_downsampled = cv2.resize(Cb, (Cb.shape[1] // 2, Cb.shape[0] // 2), interpolation=cv2.INTER_LINEAR)
    Cr_downsampled = cv2.resize(Cr, (Cr.shape[1] // 2, Cr.shape[0] // 2), interpolation=cv2.INTER_LINEAR)
    
    Y_encoded = encode_image(Y, quality, color_mode="color")
    Cb_encoded = encode_image(Cb_downsampled, quality, color_mode="color")
    Cr_encoded = encode_image(Cr_downsampled, quality, color_mode="color")
    
    return {
        "total_size": Y_encoded["header"]["file_size"] + Cb_encoded["header"]["file_size"] + Cr_encoded["header"]["file_size"],
        "Y": Y_encoded,
        "Cb": Cb_encoded,
        "Cr": Cr_encoded
    }

def decode_image(encoded_data: dict) -> np.ndarray:
    """
    Decode the Huffman-encoded data and reconstruct the image.

    Parameters
    ----------
    encoded_data : dict
        A dictionary containing the encoded image data.

    Returns
    -------
    np.ndarray
        The reconstructed image.
    """
    header = encoded_data["header"]
    data = encoded_data["data"]
    
    width, height = header["image_dimensions"]
    q_matrix = quantization_matrix(header["quality_factor"])
    dc_huffman_codes = deserialize_huffman_table(header["huffman_tables"]["dc"])
    ac_huffman_codes = deserialize_huffman_table(header["huffman_tables"]["ac"])

    ac_coefficients = run_length_decode(data["ac_encoded"], ac_huffman_codes)
    
    dc_diffs = huffman_decode(data["dc_diffs_encoded"], dc_huffman_codes)
    dc_coefficients = [0] * (len(dc_diffs)+1)
    dc_coefficients[0] = data["first_dc"]
    for i, diff in enumerate(dc_diffs):
        dc_coefficients[i + 1] = dc_coefficients[i] + diff
    
    blocks = []
    block_size = 8
    
    for i, dc in enumerate(dc_coefficients):
        block_ac = ac_coefficients[i * 63 : (i + 1) * 63]
        
        zig_zag_array = [dc] + block_ac
        quantized_block = inverse_zigzag_order(zig_zag_array, block_size)
        
        dequantized_block = dequantize(quantized_block, q_matrix)
        
        idct_block = apply_idct(dequantized_block)
        
        idct_block += 128
        idct_block = np.clip(idct_block, 0, 255).astype(np.uint8)
        blocks.append(idct_block)
    
    reconstructed_image = merge_blocks(blocks, width, height, block_size)
    
    return reconstructed_image.astype(np.uint8)

def decode_color_image(encoded_data: dict) -> np.ndarray:
    """
    Decode the Huffman-encoded color image data and reconstruct the color image.

    Parameters
    ----------
    encoded_data : dict
        A dictionary containing the encoded color image data.

    Returns
    -------
    np.ndarray
        The reconstructed color image.
    """
    Y = decode_image(encoded_data["Y"])
    Cb = decode_image(encoded_data["Cb"])
    Cr = decode_image(encoded_data["Cr"])
    
    Cb_upsampled = cv2.resize(Cb, (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
    Cr_upsampled = cv2.resize(Cr, (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
    
    img_ycbcr = cv2.merge([Y, Cb_upsampled, Cr_upsampled])
    reconstructed_img = cv2.cvtColor(img_ycbcr, cv2.COLOR_YCrCb2BGR)
    
    return reconstructed_img

def compress_with_quality(image, quality_factor)-> tuple[int, np.ndarray]:
    """
    Compress the given image with the specified quality factor.

    Parameters
    ----------
    image : ndarray
        Input image to be compressed.
    quality_factor : int
        Quality factor (e.g., 1 to 100, where higher is better quality).

    Returns
    -------
    compressed_size : int
        Size of the compressed image in bits.
    reconstructed_image : ndarray
        The reconstructed (decompressed) image.
    """
    encoded_data = encode_color_image(image, quality=quality_factor)
    compressed_size = encoded_data["total_size"]
    reconstructed_image = decode_color_image(encoded_data)
    return compressed_size, reconstructed_image