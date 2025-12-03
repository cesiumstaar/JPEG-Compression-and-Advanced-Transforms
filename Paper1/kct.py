import numpy as np
import cv2
import argparse
import matplotlib.pyplot as plt
block_size=4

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
        [16, 11, 10, 16],
        [12, 12, 14, 19],
        [14, 13, 16, 24],
        [14, 17, 22, 29]
    ])
    scale = 50 / quality
    return (base_matrix * scale).astype(np.int32)

def comput_coding_gain(R):
    diagonal_elements = np.diag(R)
    return -np.mean(np.log2(diagonal_elements))

def compute_coding_gain(cov_matrix):
    """
    Compute the coding gain as the mean of log2(σ²) of the diagonal elements
    of the covariance matrix.
    """
    d = np.diag(cov_matrix)
    return -np.mean(np.log2(d))


def divide_into_blocks(image):
    """
    Divide the image into non-overlapping blocks of size block_size x block_size.
    """
    h, w = image.shape
    print(h,w)
    blocks = []
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image[i:i+block_size, j:j+block_size]
            blocks.append(block.flatten())  # Flatten the block to a 1D vector
    print(blocks[0])
    
    return np.array(blocks)

def compute_covariance_matrix(blocks):
    """
    Compute the covariance matrix from a collection of blocks.
    Each block is assumed to be a 1D vector of size 64.
    """
    return np.cov(blocks, rowvar=False)

def compute_optimal_angle(C, i, j):
    """
    Compute the optimal rotation angle for the Givens rotation.
    """
    theta = np.arccos((abs(C[i,i]-C[j,j]))/(np.sqrt((C[i,i]-C[j,j])**2 + (C[i,j]+C[j,i])**2)))
    # print(theta,(np.sqrt((C[i,i]-C[j,j])**2 + C[i,j]-C[j,i])**2),abs(C[i,i]-C[j,j])/(np.sqrt((C[i,i]-C[j,j])**2 + C[i,j]-C[j,i])**2))
    if (C[i,i]-C[j,j])*(C[i,j]+C[j,i])>=0 :
        return theta/2
    else:
        return (np.pi-theta)/2
    

def givens_rotation_matrix(n, i, j, theta):
    """
    Generate an n x n Givens rotation matrix for indices i, j with rotation angle theta.
    """
    G = np.eye(n)
    G[i, i] = G[j, j] = np.cos(theta)
    G[i, j] = np.sin(theta)
    G[j, i] = -np.sin(theta)
    return G

def iterative_transform_design(C, max_iterations=100, tol=1e-6):
    """
    Iteratively design a transform matrix using Givens rotations while tracking coding gain.
    """
    n = C.shape[0]
    T = np.eye(n)  # Initialize transform matrix
    coding_gains = [comput_coding_gain(C)]  # Track coding gain of the original matrix

    for iteration in range(max_iterations):
        max_ratio = -np.inf
        best_pair = None
        best_theta = 0
        
        # Search for the best pair of nodes
        for i in range(n):
            for j in range(i + 1, n):
                ratio = (C[i, j] * C[j, i]) / (C[i, i] * C[j, j])
                if ratio > max_ratio:
                    max_ratio = ratio
                    best_pair = (i, j)
                    best_theta = compute_optimal_angle(C, i, j)
        
        # Stop if no significant improvement is found
        if abs(best_theta) < tol:
            break
        
        # Update covariance matrix
        i, j = best_pair
        G = givens_rotation_matrix(n, i, j, best_theta)
        C = G @ C @ G.T
        
        # Update transform matrix
        T = G @ T

        # Compute and track coding gain
        coding_gains.append(comput_coding_gain(C))

    return T, coding_gains


def compress_block(block, transform_matrix, quant_matrix):
    """
    Compress a single block using the given transform and quantization matrix.
    Handles 8x8 blocks by flattening them, applying the transform, and reshaping back.
    """
    flattened = block.flatten()
    transformed = np.matmul( transform_matrix,flattened)
    # print(transformed)
    quantized = np.round(transformed / quant_matrix.flatten())
    return quantized.reshape(block_size,block_size)

def decompress_block(quantized_block, transform_matrix, quant_matrix):
    """
    Decompress a single block using the given transform and quantization matrix.
    Handles 8x8 blocks by flattening them, applying the inverse transform, and reshaping back.
    """

    flattened = quantized_block.flatten()
    dequantized = flattened * quant_matrix.flatten()
    reconstructed = np.matmul(transform_matrix.T, dequantized)
    return reconstructed.reshape(block_size, block_size)


def compress_image(image, transform_matrix, quant_matrix):
    """
    Compress an image using the computed transform.
    """
    h, w = image.shape
    compressed = np.zeros_like(image, dtype=np.float32)
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image[i:i + block_size, j:j + block_size]
            compressed_block = compress_block(block, transform_matrix, quant_matrix)
            compressed[i:i + block_size, j:j + block_size] = compressed_block
    return compressed

def decompress_image(compressed, transform_matrix, quant_matrix):
    """
    Decompress an image using the computed transform.
    """
    h, w = compressed.shape
    print(h)
    print(w)
    decompressed = np.zeros_like(compressed, dtype=np.float32)
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = compressed[i:i + block_size, j:j + block_size]
            decompressed_block = decompress_block(block, transform_matrix, quant_matrix)
            decompressed[i:i + block_size, j:j + block_size] = decompressed_block
    return decompressed

def dct_transform(block_size):
    """
    Generate the DCT transform matrix for the given block size.
    """
    return cv2.dct(np.eye(block_size))

def klt_transform_coding_gain(cov_matrix):
    """
    Compute the Karhunen-Loève Transform (KLT) matrix from the covariance matrix.
    """
    eigenvalues,_ = np.linalg.eigh(cov_matrix)
    return -np.mean(np.log2(eigenvalues))

def plot_coding_gains(dct_gain, kct_gain, custom_gains):
    """
    Plot coding gain for DCT, KCT, and custom iterative transform method.
    """
    plt.plot(range(len(custom_gains)), custom_gains, label="Custom Method")
    plt.axhline(y=dct_gain, color="r", linestyle="--", label="DCT")
    plt.axhline(y=kct_gain, color="g", linestyle="--", label="KCT")
    plt.xlabel("Iteration")
    plt.ylabel("Coding Gain")
    plt.title("Coding Gain Comparison")
    plt.legend()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Compress and decompress a grayscale image using a custom transform.")
    parser.add_argument("--input", required=True, help="Path to the input grayscale PNG image.")
    parser.add_argument("--output", required=True, help="Path to save the decompressed PNG image.")
    parser.add_argument("--combined_output", required=True, help="Path to save the combined graph and decompressed image.")
    args = parser.parse_args()

    # Load the grayscale image
    image = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Could not load the image at {args.input}.")
        return
    image = image.astype(np.float32)

    # Divide the image into blocks and compute covariance matrix
    blocks = divide_into_blocks(image)
    covariance_matrix = compute_covariance_matrix(blocks)

    # Coding Gain for DCT
    dct_matrix = dct_transform(block_size**2)
    dct_cov = dct_matrix @ covariance_matrix @ dct_matrix.T
    dct_gain = compute_coding_gain(dct_cov)

    # Coding Gain for KCT
    kct_gain = klt_transform_coding_gain(covariance_matrix)

    # Coding Gain for Custom Method
    custom_matrix, custom_gains = iterative_transform_design(covariance_matrix)

    # Use the final transform for compression and decompression
    quant_matrix = quantization_matrix(90)
    compressed = compress_image(image, custom_matrix, quant_matrix)
    decompressed = decompress_image(compressed, custom_matrix, quant_matrix)
    decompressed = np.clip(decompressed, 0, 255).astype(np.uint8)

    # Save the decompressed image
    cv2.imwrite(args.output, decompressed)
    print(f"Decompressed image saved to {args.output}.")

    # Plot decompressed image and coding gains side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Plot decompressed image
    axes[0].imshow(decompressed, cmap='gray')
    axes[0].axis('off')
    axes[0].set_title("Decompressed Image")

    # Plot coding gains
    axes[1].plot(range(len(custom_gains)), custom_gains, label="Custom Method")
    axes[1].axhline(y=dct_gain, color="r", linestyle="--", label="DCT")
    axes[1].axhline(y=kct_gain, color="g", linestyle="--", label="KCT")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Coding Gain")
    axes[1].set_title("Coding Gain Comparison")
    axes[1].legend()

    # Save the combined image
    plt.tight_layout()
    plt.savefig(args.combined_output)
    print(f"Combined graph and decompressed image saved to {args.combined_output}.")
    plt.show()



if __name__ == "__main__":
    main()