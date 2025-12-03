import argparse
import cv2
import os
import json
from utils import *
from jpeg_compressor import encode_image, decode_image, encode_color_image, decode_color_image

def main():
    parser = argparse.ArgumentParser(description="JPEG Encoder and Decoder")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--encode", action="store_true", help="Encode an image to a compressed file")
    group.add_argument("--decode", action="store_true", help="Decode a compressed file back to an image")
    
    parser.add_argument("--image", type=str, help="Path to the input image (required for encoding)")
    parser.add_argument("--output", type=str, required=True, help="File path for encoded info or directory to save the decoded image")
    parser.add_argument("--file", type=str, help="Path to the file containing encoded data (required for decoding)")
    parser.add_argument("--quality", type=int, default=50, help="Quality factor for encoding (1-100, default: 50)")
    parser.add_argument("--color", action="store_true", help="Enable color image compression (used only with encoding)")
    parser.add_argument("--name", type=str, help="Name for the decoded image (used with decoding)")

    args = parser.parse_args()

    if args.encode:
        if not args.image:
            print("Error: --image argument is required for encoding.")
            return
        
        if not os.path.exists(args.image):
            print(f"Error: File '{args.image}' not found.")
            return
        
        img = cv2.imread(args.image)
        if img is None:
            print(f"Error: Unable to load image '{args.image}'. Please provide a valid image file.")
            return
        
        print("Starting encoding process...")
        if args.color:
            encoded_data = encode_color_image(img, quality=args.quality)
        else:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            encoded_data = encode_image(gray_img, quality=args.quality)
        
        write_encoded_data_to_file(encoded_data, args.output)

    elif args.decode:
        if not args.file:
            print("Error: --file argument is required for decoding.")
            return
        if not os.path.exists(args.file):
            print(f"Error: File '{args.file}' not found.")
            return
        
        if not os.path.isdir(args.output):
            print(f"Error: Output directory '{args.output}' does not exist.")
            return
        
        if not args.name:
            print("Error: --name argument is required for decoding.")
            return

        print("Starting decoding process...")

        encoded_data = read_encoded_data_from_file(args.file)

        if "Y" in encoded_data.keys():
            reconstructed_img = decode_color_image(encoded_data)
        else:
            reconstructed_img = decode_image(encoded_data)
        
        output_path = os.path.join(args.output, args.name)
        cv2.imwrite(output_path, reconstructed_img)
        print(f"Decoded image successfully saved to {output_path}")

if __name__ == "__main__":
    main()
