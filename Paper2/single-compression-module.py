# compression.py
import numpy as np
import cv2
import struct
import json
from diffusion import EdgeEnhancingDiffusion
from rectangular_binarytree import RecursiveImageCompression
from Huffman_coder import encode_with_header
from Huffman_coder import decode_with_header
import os
class ReedCompressor:
    def __init__(self):
        pass
    
    def compress(image, sigma=0.8, lambda_param=0.4, c=0.2, a=100, l=1, max_depth=25, 
                 entropy_coder="huffman", interpolation_flag=0, output_file="compressed_image.bin"):
        """
        Compress image using R-EED method and store data in a file.

        Args:
            image (np.ndarray): Input image
            entropy_coder (str): Compression method ("none" or "huffman")
            output_file (str): Output file name
        
        Returns:
            None
        """

        coder = "huffman" if entropy_coder == "huffman" else None
        
        # Rescale brightness
        # rescaled_image = ImageProcessor.rescale_brightness(image)

        # Compress image
        compressor = RecursiveImageCompression(image, a, l, sigma, lambda_param, c, max_depth)
        print("Compressor has started!")
        mask, tree_structure, stored_pixels, lambda_decompressor = compressor.recursive_split()

        # Theoretical size
        the_size = (len(tree_structure) + len(stored_pixels) * 5)//8
        # Encode tree structure
        encoded_tree = ''.join('1' if char == '(' else '0' for char in tree_structure)
        
        # Huffman compress pixel data
        if coder != None:
            compressed_pixel_data = encode_with_header(stored_pixels)
        else:
            compressed_pixel_data = stored_pixels

        # Store in file
        header = {
            "image_size": image.shape,
            "entropy_coder": "0001" if entropy_coder == "huffman" else "0000",
            "parameters": {"sigma": sigma, "lambda": lambda_decompressor, "a": a, "l": l, "c": c, "max_depth": max_depth},
            "interpolation_flag": interpolation_flag,
        }
        
        with open(output_file, "wb") as f:
            # Write header
            header_json = json.dumps(header).encode('utf-8')
            f.write(struct.pack("I", len(header_json)))  # Length of header
            f.write(header_json)

            # Write tree structure
            tree_byte_array = int(encoded_tree, 2).to_bytes((len(encoded_tree) + 7) // 8, byteorder='big')
            f.write(struct.pack("I", len(encoded_tree)))  # Length of tree structure in bits
            f.write(tree_byte_array)

            # Write pixel data
            if entropy_coder == "huffman":
                f.write(compressed_pixel_data)
            else:
                f.write(bytearray(stored_pixels))
        
        print(f"Compressed data saved to {output_file}.")

        return the_size
    
    def decompress(input_file, output_file="decompressed_image.png"):
        """
        Decompress image from a file.

        Args:
            input_file (str): File name of the compressed data
        
        Returns:
            dict: Decompressed image data
        """
        
        
        with open(input_file, "rb") as f:
            # Read header
            header_len = struct.unpack("I", f.read(4))[0]
            header_json = f.read(header_len).decode('utf-8')
            header = json.loads(header_json)

            # Read tree structure
            tree_bit_len = struct.unpack("I", f.read(4))[0]
            tree_byte_len = (tree_bit_len + 7) // 8
            tree_byte_array = f.read(tree_byte_len)
            tree_bits = bin(int.from_bytes(tree_byte_array, byteorder='big'))[2:].zfill(tree_bit_len)
            tree_structure = ['(' if bit == '1' else ')' for bit in tree_bits]

            # Read pixel data
            pixel_data = f.read()
            if header["entropy_coder"] == "0001":  # Huffman
                decompressed_pixels = decode_with_header(pixel_data.decode('utf-8'))
            else:
                decompressed_pixels = list(pixel_data)

            # Map header attributes to variables with the same names
            # Accessing specific parts of the header
            image_size = header["image_size"]
            entropy_coder = header["entropy_coder"]
            parameters = header["parameters"]
            interpolation_flag = header["interpolation_flag"]

            # Example of using one of the parameters
            sigma = parameters["sigma"]
            lambda_param = parameters["lambda"]
            print("decompressor using lambda_param ", lambda_param)
            a = parameters["a"]
            l = parameters["l"]
            c = parameters["c"]
            max_depth = parameters["max_depth"]
            
            # Decompress image
            Decompressor = RecursiveImageCompression(0, sigma, lambda_param, c, a, l, max_depth)
            print("Decompressor has started!")
            reconstruced_mask, reconstruced_masked_image = Decompressor.reconstruct_boolean_tag(tree_structure, decompressed_pixels, image_size)
            
            # Diffuser
            Diffuser = EdgeEnhancingDiffusion(sigma = sigma, lambda_param=lambda_param)
            decompressed_image = Diffuser.edge_enhancing_diffusion(reconstruced_masked_image, reconstruced_mask, c = c, iterations=3000)
            
            # swapper_decompressed_image = Diffuser.interpolation_swapper(decompressed_image, reconstruced_mask)

            # # Point Optimization Wrong 
            # updated_masked_image = Diffuser.point_optimizer(reconstruced_masked_image, decompressed_image, reconstruced_mask)
            # decompressed_image = Diffuser.edge_enhancing_diffusion(updated_masked_image, reconstruced_mask, c = c, iterations=1000)
            
            # Save the decompressed image using cv2
            decompressed_image_uint8 = (decompressed_image).astype(np.uint8)  # Ensure 8-bit range (0-255)
            cv2.imwrite(output_file, decompressed_image_uint8)
            cv2.imwrite('without_swapper.png', decompressed_image.astype(np.uint8))
            print(f"Decompressed image saved to {output_file}")


def main(input_file, a, l, max_depth, task):
    # Extract base name (without extension) for folder and file naming
    if task == 1:
        decompressed_file = os.path.join('.', f"decompressed.png")
        ReedCompressor.decompress(input_file=input_file, output_file=decompressed_file)
        return

    base_name = os.path.splitext(input_file)[0]
    results_file = f"temp_results_{base_name}.txt"
    output_folder = f"{base_name}_results_temp"

    # Create a folder for decompressed images if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    with open(results_file, "a") as f:  # Open results file in append mode
        # Input image file
        image = cv2.imread(input_file, cv2.IMREAD_GRAYSCALE)  # Read in grayscale
        
        # Check if the image was loaded successfully
        if image is None:
            print(f"Error: Image '{input_file}' not found.", file=f)
            return

        # Compress the image
        compressed_file = "compressed_image.bin"
        the_size = ReedCompressor.compress(
            image=image,
            sigma=0.8,
            lambda_param=0.4,
            c=0.2,
            a=a,
            l=l,
            max_depth=max_depth,
            entropy_coder="None",
            interpolation_flag=0,
            output_file=compressed_file
        )

        print(f"Running compression with a={a}, l={l}, max_depth={max_depth}", file=f)
        # Print compressed file size
        compressed_file_size = os.path.getsize(compressed_file)
        print(f"Compressed file size (in bytes): {compressed_file_size}", file=f)

        # Calculate compression ratio
        compression_ratio = (image.shape[0] * image.shape[1]) / compressed_file_size
        print(f"Compression ratio: {compression_ratio:.2f}", file=f)

        # Decompress the image
        decompressed_file = os.path.join(output_folder, f"decompressed_a{a}_l{l}_d{max_depth}.png")
        ReedCompressor.decompress(input_file=compressed_file, output_file=decompressed_file)

        decompressed_image = cv2.imread(decompressed_file, cv2.IMREAD_GRAYSCALE)  # Read decompressed image
        
        # without_swap = cv2.imread('without_swapper.png', cv2.IMREAD_GRAYSCALE)
        object_image = cv2.imread('object_image_tmp.png', cv2.IMREAD_GRAYSCALE)
        test_image = cv2.imread(input_file, cv2.IMREAD_GRAYSCALE)

        # Calculate MSE
        # msewithout = np.mean((without_swap - test_image) ** 2)
        mse = np.mean((decompressed_image - test_image) ** 2)
        mse2 = np.mean((object_image - test_image) ** 2)

        # Print MSE values
        print(f"Mean Squared Error (MSE): {mse} (without point optimization at end) and {mse2} (with point optimization)", file=f)

        # Theoretical results
        compression_ratio = (image.shape[0] * image.shape[1]) / the_size
        print(f"Theoretical Compression ratio ( including the data for point optimization ): {compression_ratio:.2f}", file=f)

        # Completion message
        print("Compression and decompression process completed.", file=f)

if __name__ == "__main__":
    import argparse

    # Initialize argument parser
    parser = argparse.ArgumentParser(
        description="A script to compress or decompress image files.",
        epilog=(
            "Examples:\n"
            "  High Compression (~45:1 ratio):\n"
            "    python script.py --input_file trui.png --a 25 --l 0.9 --max_depth 8 --task 0\n\n"
            "  Moderate Compression (~17:1 ratio):\n"
            "    python script.py --input_file peppers.png --a 300 --l 0.9 --max_depth 11 --task 0\n\n"
            "  Decompression:\n"
            "    python script.py --input_file walter_compressed.png --task 1\n\n"
            "Task:\n"
            "  0 = Compression\n"
            "  1 = Decompression\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Adding arguments
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--a",
        type=int,
        default=25,
        help="Parameter controlling compression quality. ",
    )
    parser.add_argument(
        "--l",
        type=float,
        default=0.9,
        help="Parameter controlling quantization levels. ",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=8,
        help="Parameter controlling maximum depth. ",
    )
    parser.add_argument(
        "--task",
        type=int,
        choices=[0, 1],
        required=True,
        help="Task type: 0 for compression, 1 for decompression.",
    )

    # Parse the arguments
    args = parser.parse_args()

    # Display help message for specific compression ratios
    if args.task == 0:
        if args.a == 25 and args.l == 0.9 and args.max_depth == 8:
            print("Compression Ratio: ~45:1 (Recommended parameters for high compression)")
        elif args.a == 300 and args.l == 0.9 and args.max_depth == 11:
            print("Compression Ratio: ~17:1 (Recommended parameters for moderate compression)")

    # Call the main function with parsed arguments
    main(args.input_file, args.a, args.l, args.max_depth, args.task)

# Example Usage
"""
Example 1: High Compression (~45:1 ratio)
Run this in the terminal:
    python script.py --input_file trui.png --a 25 --l 0.9 --max_depth 8 --task 0

Example 2: Moderate Compression (~17:1 ratio)
Run this in the terminal:
    python script.py --input_file peppers.png --a 300 --l 0.9 --max_depth 11 --task 0

Example 3: Decompression
Run this in the terminal:
    python script.py --input_file walter_compressed.png --task 1
"""    
