# Submission Structure and Instructions to Run Code

---
## Submission Structure
- **`JPEG_Results/`** 
  - `Raw_RMSE_BPP_Results/` consists of the RMSE vs BPP plots for 20 raw images taken from `https://unsplash.com/s/photos/raw` along with `barbara256.png` and `goi1.png`.

  - `Yale_RMSE_BPP_Results/` consists of the RMSE vs BPP plots for 20 images taken from the Yale Database.

- `JPEG Compressor/` consists of the code for JPEG compression.

- `Paper1/` consists of the implementation of the paper `Haoming Chen and Bing Zeng, ”New Transforms Tightly Bounded by
DCT and KLT”`.

- `Paper2/` consists of the implementation of the paper `C. Schmaltz, J. Weickert, and A. Bruhn, ”Beating the Quality of JPEG
2000 with Anisotropic Diffusion”`. Instructions to run the code are present inside the folder.

- `report.pdf` consists of the report.

## Key Modules in JPEG Compressor

The implementation is divided into the following Python files:

- **`dct.py`**: 
  Implements the Discrete Cosine Transform (DCT) and its inverse (IDCT) to transform image data between spatial and frequency domains.

- **`quantization.py`**: 
  Contains logic for quantization and dequantization of DCT coefficients, controlled by quality factors to balance compression and image quality.

- **`huffman.py`**: 
  Encodes and decodes quantized data using Huffman coding for efficient lossless compression of the bitstream.

- **`jpeg_compressor.py`**: 
  Integrates all steps of the JPEG compression pipeline, including color space conversion, block processing, DCT, quantization, Huffman encoding, and their respective decoding processes.

- **`utils.py`**: 
  Provides utility functions such as:
  - Dividing an image into non-overlapping blocks.
  - Generating and applying zigzag ordering for DCT coefficients.
  - Handling file operations like reading and writing encoded data.
  - Loading and resizing images for processing.

- **`quality_simulation.py`**: 
  Simulates compression at varying quality factors for a set of images and computes metrics such as RMSE and BPP. Additionally, it visualizes the trade-off between image quality and compression efficiency using plots.

- **`metrics.py`**: 
  Computes performance metrics, including:
  - **Root Mean Squared Error (RMSE)**: Measures the reconstruction quality by comparing the original and decompressed images.
  - **Bits Per Pixel (BPP)**: Calculates the compression efficiency based on the compressed file size and the image dimensions.



## Encoding an Image
To encode an image into a compressed file, use the following command:

```bash
python main.py --encode --image <image_path> --output <output_file> --quality <quality_factor> [--color]
```

### Parameters

- `--encode`: Specifies that the operation is encoding.
- `--image <image_path>`: Path to the input image file to be encoded.
- `--output <output_file>`: File path where the encoded data will be saved.
- `--quality <quality_factor> (optional)`: Sets the quality factor for compression (range: 1–100). The default value is 50.
- `--color (optional)`: Enables color image compression. If omitted, the image will be encoded in grayscale.

### Example

```bash
python main.py --encode --image input.jpg --output compressed.pkl --quality 75 --color
```

## Decoding an Image

To decode a previously compressed file back into an image, use the following command:

```bash
python main.py --decode --file <input_file> --output <output_directory>  --name <output_name>
```

### Parameters:

- `--decode`: Specifies that the operation is decoding.
- `--file <input_file>`: Path to the file containing the encoded data.
- `--output <output_directory>`: Directory where the decoded image will be saved.
- `--name <output_name>`: Name of the output image file (e.g., decoded.jpg).

### Example
```bash
python main.py --decode --file compressed.pkl --output ./output --name decoded.jpg
```

## RMSE vs BPP plots
In order to get the RMSE vs BPP plots run the following command after changing the directory of images present and output directory for the plots in `quality_simulation`:
```bash
python3 quality_simulation.py
```

## Paper 1:

In order to get the graph of coding gain in the custom method vs coding gain in DCT and KLT, run the following command:

```bash
python3 kct.py --input <input-image> --output <output-image> --combined_output <image-containing-plot-and-decompressed-image>
``` 
