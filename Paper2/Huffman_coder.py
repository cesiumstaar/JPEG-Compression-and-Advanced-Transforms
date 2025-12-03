import heapq
from collections import defaultdict

class HuffmanNode:
    def __init__(self, symbol: str = None, frequency: int = 0):
        self.symbol = symbol
        self.frequency = frequency
        self.left = None
        self.right = None

    def __lt__(self, other: "HuffmanNode") -> bool:
        return self.frequency < other.frequency

def build_huffman_tree(frequency_dict: dict[int, int]) -> HuffmanNode:
    """
    Builds a Huffman tree from a dictionary of symbol frequencies.
    
    Parameters
    ----------
    frequency_dict : dict
        A dictionary where keys are symbols and values are their frequencies.
        
    Returns
    -------
    HuffmanNode
        The root of the Huffman tree.        
    """
    heap = [HuffmanNode(symbol, freq) for symbol, freq in frequency_dict.items()]
    heapq.heapify(heap)
    
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        merged = HuffmanNode(frequency=node1.frequency + node2.frequency)
        merged.left = node1
        merged.right = node2
        heapq.heappush(heap, merged)
    
    return heap[0]

def generate_huffman_codes(node: HuffmanNode, prefix: str = "", code_dict: dict[int, str] = None) -> dict[int, str]:
    """
    Recursively generates Huffman codes from a Huffman tree.
    
    Parameters
    ----------
    node : HuffmanNode
        The current node in the Huffman tree.
    prefix : str, optional
        The current prefix for the code (default is an empty string).
    code_dict : dict, optional
        A dictionary to store the generated codes (default is None).
        
    Returns
    -------
    dict
        A dictionary where keys are symbols and values are their Huffman codes.
    """
    if code_dict is None:
        code_dict = {}
    
    if node.symbol is not None:
        code_dict[node.symbol] = prefix
    else:
        generate_huffman_codes(node.left, prefix + "0", code_dict)
        generate_huffman_codes(node.right, prefix + "1", code_dict)
    
    return code_dict

def huffman_encode(data: list[int]) -> tuple[dict[int, str], HuffmanNode]:
    """
    Encodes data using Huffman coding.
    
    Parameters
    ----------
    data : list
        A list of symbols (coefficients).
        
    Returns
    -------
    tuple
        A tuple containing:
        - A dictionary where keys are symbols and values are their Huffman codes.
        - The root of the Huffman tree.
    """
    frequency_dict = defaultdict(int)
    for symbol in data:
        frequency_dict[int(symbol)] += 1
    
    huffman_tree = build_huffman_tree(frequency_dict)
    code_dict = generate_huffman_codes(huffman_tree)
    
    return code_dict, huffman_tree

def huffman_decode(encoded_data: list[str], huffman_codes: dict[int,str]) -> list[int]:
    """
    Decodes Huffman-encoded data using a Huffman tree.
    
    Parameters
    ----------
    encoded_data : list
        A list of encoded coefficients.
    huffman_codes : dict
        A dictionary mapping symbols to Huffman codes.
        
    Returns
    -------
    list
        A list of decoded symbols.
    """
    decoded_data = []
    for code in encoded_data:
        decoded_data.append(next((int(key) for key, value in huffman_codes.items() if value == code), None))
    
    return decoded_data

def run_length_encode(coefficients: list[int], code_dict: dict[int, str]) -> list[tuple[int, int, str]]:
    """
    Performs run-length encoding on a list of coefficients.
    
    Parameters
    ----------
    coefficients : list
        A list of integer coefficients to be run-length encoded.
    code_dict : dict
        A dictionary mapping coefficients to their Huffman codes.
        
    Returns
    -------
    list
        A list of tuples (run length, code length, Huffman code) for each run of non-zero coefficients.
    """
    triples = []
    zero_count = 0
    for x,coef in enumerate(coefficients):
        if coef == 0:
            zero_count += 1
        else:
            while zero_count > 15:
                triples.append((15, 0, 0))
                zero_count -= 15
            triples.append((zero_count, len(code_dict[coef]), code_dict[coef]))
            zero_count = 0   
        if (x+1)%63 == 0:
            if zero_count > 0:
                triples.append((0, 0, 0))
            zero_count = 0
    return triples

def run_length_decode(triples: list[tuple[int, int, str]], code_dict: dict[str, int]) -> list[int]:
    """
    Decodes run-length encoded data.
    
    Parameters
    ----------
    triples : list
        A list of tuples (run length, code length, Huffman code).
    code_dict : dict
        A dictionary mapping Huffman codes back to their coefficients.
        
    Returns
    -------
    list
        A list of decoded coefficients.
    """
    coefficients = []
    for run, size, code in triples:
        if run == 0 and size == 0 and code == 0:
            if len(coefficients)%63 == 0:
                coefficients += [0] * 63
                continue
            coefficients += [0] * ((63 - len(coefficients)%63)%63)
        elif run == 15 and size == 0 and code == 0:
            coefficients += [0] * 15
        else:
            coefficients += [0] * run
            coefficients.append(next((key for key, value in code_dict.items() if value == code), None))
    return coefficients

import struct

def encode_with_header(data: list[int]) -> bytes:
    """
    Encodes the data along with the Huffman code dictionary length and the code dictionary itself.
    
    Parameters
    ----------
    data : list[int]
        A list of symbols (coefficients).
        
    Returns
    -------
    bytes
        A binary stream containing the length of the code dictionary, the code dictionary, and the compressed data.
    """
    # Step 1: Get the Huffman codes
    code_dict, huffman_tree = huffman_encode(data)
    
    # Step 2: Convert the code dictionary to a binary representation
    # Convert the dictionary length to a 32-bit integer and the dictionary itself to binary.
    header_length = len(code_dict)
    
    # Create the header as a binary stream
    header_bits = bin(header_length)[2:].zfill(32)  # Length of the code dictionary in 32 bits
    
    # Create the code dictionary as a binary string
    dict_bits = ""
    for symbol, code in code_dict.items():
        dict_bits += bin(symbol)[2:].zfill(32) + bin(len(code))[2:].zfill(8) + code  # symbol, length of code, code
    
    # Step 3: Convert the data into the Huffman codes (compressed data)
    compressed_bits = "".join(code_dict[symbol] for symbol in data)
    
    # Combine the header, dictionary, and compressed data into one binary stream
    final_bits = header_bits + dict_bits + compressed_bits
    
    # Convert the final binary string into bytes and return
    return int(final_bits, 2).to_bytes((len(final_bits) + 7) // 8, byteorder='big')


def decode_with_header(encoded_data: bytes) -> list[int]:
    """
    Decodes the binary stream back into the original data by extracting the header and using the code dictionary.
    
    Parameters
    ----------
    encoded_data : bytes
        The binary stream containing the length of the code dictionary, the code dictionary, and the compressed data.
        
    Returns
    -------
    list[int]
        A list of decoded symbols.
    """
    # Step 1: Convert the bytes to a binary string
    binary_data = bin(int.from_bytes(encoded_data, byteorder='big'))[2:].zfill(len(encoded_data) * 8)
    
    # Step 2: Extract the length of the code dictionary (first 32 bits)
    header_length = int(binary_data[:32], 2)
    binary_data = binary_data[32:]
    
    # Step 3: Extract the code dictionary
    code_dict = {}
    for _ in range(header_length):
        # For each symbol, extract the symbol (32 bits), the code length (8 bits), and the Huffman code
        symbol = int(binary_data[:32], 2)
        code_length = int(binary_data[32:40], 2)
        huffman_code = binary_data[40:40 + code_length]
        code_dict[symbol] = huffman_code
        binary_data = binary_data[40 + code_length:]
    
    # Step 4: Decode the compressed data using the code dictionary
    reversed_code_dict = {code: symbol for symbol, code in code_dict.items()}
    
    current_code = ""
    decoded_data = []
    
    for bit in binary_data:
        current_code += bit
        if current_code in reversed_code_dict:
            decoded_data.append(reversed_code_dict[current_code])
            current_code = ""
    
    return decoded_data


# # Sample larger input data (list of integers)
# sample_data = [
#     12, 15, 12, 9, 9, 9, 15, 12, 9, 15, 15, 9, 
#     5, 3, 8, 13, 12, 15, 4, 3, 6, 8, 6, 11, 
#     14, 9, 7, 10, 5, 15, 7, 8, 6, 10, 9, 12, 
#     3, 5, 8, 11, 14, 15, 9, 10, 8, 15, 12, 13, 
#     14, 7, 6, 12, 9, 13, 14, 15, 7, 12, 6, 15, 
#     9, 11, 8, 15, 14, 13, 9, 10, 5, 7, 13, 12
# ]

# # Encode the data with header
# encoded_data = encode_with_header(sample_data)

# # Print the final binary bits (clubbed object) as a string
# final_bits = bin(int.from_bytes(encoded_data, byteorder='big'))[2:].zfill(len(encoded_data) * 8)
# print("Final bits (clubbed object):")
# print(final_bits)

# # Decode the encoded data back to the original data
# decoded_data = decode_with_header(encoded_data)

# # Print the decoded data
# print("\nDecoded Data:")
# print(decoded_data)

# # Verify that the decompressed data matches the original data
# if decoded_data == sample_data:
#     print("\nDecompression successful: The data matches the original.")
# else:
#     print("\nDecompression failed: The data does not match the original.")

# # Comparison with list * 8 bits
# # Calculating the total bits used by the list * 8 bits
# total_bits_list = len(sample_data) * 8
# print(f"\nTotal bits used by list * 8 bits: {total_bits_list}")

# # Calculating the total bits used by the compressed data (the final bits)
# total_bits_compressed = len(final_bits)
# print(f"Total bits used by the compressed data: {total_bits_compressed}")

# # Calculate the compression ratio
# compression_ratio = total_bits_list / total_bits_compressed
# print(f"Compression Ratio (list bits / compressed bits): {compression_ratio:.2f}")
