import heapq
from collections import defaultdict
from bitarray import bitarray

class HuffmanNode:
    def __init__(self, symbol: int = None, frequency: int = 0):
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

def generate_huffman_codes(node: HuffmanNode, prefix: str = "", symbol_to_code: dict[int, str] = None, code_to_symbol: dict[str,int] = None) -> tuple[dict[int, str], dict[str,int]]:
    """
    Recursively generates Huffman codes from a Huffman tree.
    
    Parameters
    ----------
    node : HuffmanNode
        The current node in the Huffman tree.
    prefix : str, optional
        The current prefix for the code (default is an empty string).
    symbol_to_code : dict, optional
        A dictionary mapping symbols to their Huffman codes.
    code_to_symbol : dict, optional
        A dictionary mapping Huffman codes back to symbols.
        
    Returns
    -------
    tuple
        A tuple containing:
        - A dictionary mapping symbols to Huffman codes.
        - A dictionary mapping Huffman codes back to symbols.
    """
    if symbol_to_code is None:
        symbol_to_code = {}
    if code_to_symbol is None:
        code_to_symbol = {}
    
    if node.symbol is not None:
        symbol_to_code[node.symbol] = prefix
        code_to_symbol[prefix] = node.symbol
    else:
        generate_huffman_codes(node.left, prefix + "0", symbol_to_code, code_to_symbol) 
        generate_huffman_codes(node.right, prefix + "1", symbol_to_code, code_to_symbol)
    
    return symbol_to_code, code_to_symbol

def huffman_encode(data: list[int]) -> tuple[dict[int, str], dict[str,int]]:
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
        - A dictionary mapping symbols to Huffman codes.
        - A dictionary mapping Huffman codes back to symbols.
    """
    frequency_dict = defaultdict(int)
    for symbol in data:
        frequency_dict[int(symbol)] += 1
    
    huffman_tree = build_huffman_tree(frequency_dict)
    symbol_to_code, code_to_symbol = generate_huffman_codes(huffman_tree)
    
    return symbol_to_code, code_to_symbol

def huffman_decode(encoded_data: list[str], huffman_codes: dict[str,int]) -> list[int]:
    """
    Decodes Huffman-encoded data using a Huffman tree.
    
    Parameters
    ----------
    encoded_data : list
        A list of encoded coefficients.
    huffman_codes : dict
        A dictionary mapping Huffman codes back to symbols.
        
    Returns
    -------
    list
        A list of decoded symbols.
    """
    decoded_data = []
    for code in encoded_data:
        decoded_data.append(huffman_codes[code])
    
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
                triples.append((15, 0, '0'))
                zero_count -= 15
            triples.append((zero_count, len(code_dict[coef]), code_dict[coef]))
            zero_count = 0   
        if (x+1)%63 == 0:
            if zero_count > 0:
                triples.append((0, 0, '0'))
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
        if run == 0 and size == 0 and code == '0':
            if len(coefficients)%63 == 0:
                coefficients += [0] * 63
                continue
            coefficients += [0] * ((63 - len(coefficients)%63)%63)
        elif run == 15 and size == 0 and code == '0':
            coefficients += [0] * 15
        else:
            coefficients += [0] * run
            coefficients.append(code_dict[code])
    return coefficients

def serialize_huffman_table(huffman_codes: dict[str, int]) -> bitarray:
    """
    Serializes a Huffman table (dictionary of Huffman codes) into
    a bitstream for storage or transmission, handling negative symbols.

    Parameters
    ----------
    huffman_codes : dict
        A dictionary where keys are Huffman codes and values are symbols.

    Returns
    -------
    bitarray
        A bitstream representing the serialized Huffman table.
    """
    bitstream = bitarray()
    
    for code, symbol in huffman_codes.items():
        code_length = len(code)
        bitstream += bitarray(f"{code_length:012b}")
        bitstream += bitarray(code)
        if symbol < 0:
            symbol += 2048
            bitstream += bitarray('1')
        else:
            bitstream += bitarray('0')

        if symbol == 0:
            bitstream += bitarray('0001')
            bitstream += bitarray('0')
            continue
        symbol_length = symbol.bit_length()
        bitstream += bitarray(f"{symbol_length:04b}")
        bitstream += bitarray(f"{symbol:0{symbol_length}b}")

    return bitstream

def deserialize_huffman_table(bitstream: bitarray) -> dict[str, int]:
    """
    Deserializes a Huffman table (bitstream) into a dictionary of Huffman codes.

    Parameters
    ----------
    bitstream : bitarray
        A bitstream representing the serialized Huffman table.

    Returns
    -------
    dict
        A dictionary where keys are Huffman codes and values are symbols.
    """

    huffman_codes = {}
    while len(bitstream)>0:
        code_length = int(bitstream[:12].to01(), 2)
        bitstream = bitstream[12:]
        code = bitstream[:code_length].to01()
        bitstream = bitstream[code_length:]
        is_negative = bitstream[0]
        bitstream = bitstream[1:]
        symbol_length = int(bitstream[:4].to01(), 2)
        bitstream = bitstream[4:]
        symbol = int(bitstream[:symbol_length].to01(), 2)
        bitstream = bitstream[symbol_length:]
        if is_negative:
            symbol -= 2048
        huffman_codes[code] = symbol

    return huffman_codes