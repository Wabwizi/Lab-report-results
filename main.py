import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from typing import Tuple, List, Dict, Any

plt.style.use('ggplot')

def calculate_entropy(p: float) -> float:
    """
    Calculates the binary entropy H(p).
    
    H(p) = -p * log2(p) - (1-p) * log2(1-p)
    
    Handles the edge cases where p=0 or p=1, where H(p) = 0.
    """
    if p == 0 or p == 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)

def generate_bernoulli_sequence(n: int, p: float) -> np.ndarray:
    """
    Generates an Erdős–Rényi G(n, p) random graph and returns
    its corresponding Bernoulli sequence (the flattened upper triangle
    of its adjacency matrix).
    
    Args:
        n (int): Number of vertices.
        p (float): Edge probability.
        
    Returns:
        np.ndarray: A 1D array of 0s and 1s representing the
                    N = n*(n-1)/2 potential edges.
    """
    # 1. Generate the G(n, p) graph
    g = nx.erdos_renyi_graph(n, p)
    
    # 2. Get the adjacency matrix as a numpy array
    #    (dtype=int ensures 0s and 1s)
    adj_matrix = nx.to_numpy_array(g, dtype=int)
    
    # 3. Extract the upper triangle (k=1 excludes the diagonal)
    #    This is the list of all N potential edges.
    indices = np.triu_indices(n, k=1)
    bernoulli_sequence = adj_matrix[indices]
    
    return bernoulli_sequence

def run_simulation(n: int, p_values: List[float]) -> pd.DataFrame:
    """
    Runs the full compression simulation across a range of p values
    for a fixed number of nodes n.
    
    Args:
        n (int): The number of nodes (fixed for this run).
        p_values (List[float]): A list of probabilities to test.
        
    Returns:
        pd.DataFrame: A DataFrame containing all simulation results.
    """
    
    results = []
    
    # Calculate the total number of potential edges (N)
    # This is the "Original Size" in bits.
    N = (n * (n - 1)) / 2
    if N == 0:
        raise ValueError("n must be 2 or greater to have edges.")

    for p in p_values:
        # --- 1. Generate Graph and Sequence ---
        sequence = generate_bernoulli_sequence(n, p)
        
        # --- 2. Analyze the Sequence ---
        # Count the number of 1s (edges) and 0s (non-edges)
        n_ones = np.sum(sequence)
        n_zeros = N - n_ones
        
        # --- 3. Calculate Theoretical (Entropy-Based) Sizes ---
        # H(p) is the *average* bits per symbol
        H_p = calculate_entropy(p)
        
        # The theoretical compressed size for a sequence of length N
        # is N * H(p). This is the *expected* size.
        theoretical_compressed_size = N * H_p
        
        # The theoretical compression ratio
        # Avoid division by zero if H(p) = 0
        theoretical_ratio = (1 / H_p) if H_p > 0 else float('inf')
        
        # --- 4. Calculate Actual "Ideal" Compressed Size ---
        # This is the core of the lab. An ideal compressor (like
        # Arithmetic Coding) would compress this *specific* sequence
        # to its Shannon information content.
        #
        # Size = -n_zeros * log2(1-p) - n_ones * log2(p)
        #
        # This formula is the sum of the self-information of
        # each symbol in the sequence.
        
        # Handle log(0) edge cases
        if p == 0 and n_ones > 0:
            # This is infinitely surprising, (log2(0) = -inf)
            # but it should be impossible to get a 1 if p=0.
            # We'll set the size to 0 as the sequence is all 0s.
            actual_compressed_size = 0.0
        elif p == 1 and n_zeros > 0:
            # Similarly, impossible to get a 0 if p=1.
            # We'll set the size to 0 as the sequence is all 1s.
            actual_compressed_size = 0.0
        elif p == 0 or p == 1:
            # p=0, n_ones=0 OR p=1, n_zeros=0.
            # The sequence is perfectly predictable. Size = 0.
            actual_compressed_size = 0.0
        else:
            # The general case
            actual_compressed_size = \
                -n_zeros * math.log2(1 - p) - n_ones * math.log2(p)
        
        # --- 5. Calculate Actual Compression Ratio ---
        # (Original Size / Actual Compressed Size)
        if actual_compressed_size > 0:
            actual_ratio = N / actual_compressed_size
        else:
            # If size is 0, ratio is infinite
            actual_ratio = float('inf')

        # --- 6. Store Results ---
        results.append({
            'n': n,
            'p': p,
            'Original_Size_N (bits)': N,
            'H(p)': H_p,
            'Theoretical_Size (N*H(p))': theoretical_compressed_size,
            'Actual_Compressed_Size (bits)': actual_compressed_size,
            'Theoretical_Ratio (1/H(p))': theoretical_ratio,
            'Actual_Ratio (N/Actual_Size)': actual_ratio,
            'n_ones (edges)': n_ones,
            'n_zeros (non-edges)': n_zeros
        })

    return pd.DataFrame(results)

def plot_results(df: pd.DataFrame) -> None:
    """
    Creates and displays the two required plots from the results DataFrame.
    """
    
    # --- Plot 1: Compressed Size vs. p ---
    plt.figure(figsize=(12, 6))
    plt.plot(df['p'], df['Theoretical_Size (N*H(p))'], 
             label='Theoretical Size (N * H(p))', 
             linestyle='--', linewidth=3)
    plt.plot(df['p'], df['Actual_Compressed_Size (bits)'], 
             label='Actual Compressed Size (from sequence)', 
             linestyle='-', marker='o', markersize=4)
    plt.plot(df['p'], df['Original_Size_N (bits)'], 
             label='Original Size (N bits)', 
             linestyle=':', color='gray')
    
    plt.title(f'Compressed Size vs. Edge Probability p (n={df["n"].iloc[0]})', 
              fontsize=16)
    plt.xlabel('Probability (p)', fontsize=12)
    plt.ylabel('Size (in bits)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # --- Plot 2: Compression Ratio vs. p ---
    # We'll cap the ratio at a high value for p near 0 or 1
    # to make the plot readable.
    max_ratio = 50 
    df_plot = df.copy()
    df_plot['Theoretical_Ratio (1/H(p))'] = \
        df_plot['Theoretical_Ratio (1/H(p))'].clip(upper=max_ratio)
        
    df_plot['Actual_Ratio (N/Actual_Size)'] = \
        df_plot['Actual_Ratio (N/Actual_Size)'].clip(upper=max_ratio) 
    
    plt.figure(figsize=(12, 6))
    plt.plot(df_plot['p'], df_plot['Theoretical_Ratio (1/H(p))'], 
             label='Theoretical Ratio (1 / H(p))', 
             linestyle='--', linewidth=3)
    plt.plot(df_plot['p'], df_plot['Actual_Ratio (N/Actual_Size)'], 
             label='Actual Ratio (from sequence)', 
             linestyle='-', marker='o', markersize=4)
    
    plt.title(f'Compression Ratio vs. Edge Probability p (n={df["n"].iloc[0]})', 
              fontsize=16)
    plt.xlabel('Probability (p)', fontsize=12)
    plt.ylabel('Compression Ratio (Original / Compressed)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.show()

# --- Main execution block ---
if __name__ == "__main__":
    
    # --- Configuration ---
    N_NODES = 100       # Number of nodes in the graph
    
    # Generate a range of p values from 0.01 to 0.99
    # We avoid 0 and 1 for easier log calculations
    P_VALUES = np.linspace(0.01, 0.99, 49).tolist()
    
    # --- Run Simulation ---
    print(f"--- Running simulation for n={N_NODES} ---")
    simulation_data = run_simulation(N_NODES, P_VALUES)
    
    # --- Display Results Table ---
    print("\n--- Simulation Results (Sample) ---")
    # Show head, tail, and the middle (around p=0.5)
    with pd.option_context('display.max_rows', None, 
                           'display.max_columns', None, 
                           'display.width', 1000):
        print(simulation_data.iloc[[0, 1, 2, 23, 24, 25, -3, -2, -1]])
    
    # --- Plot Results ---
    print("\n--- Generating plots ---")
    plot_results(simulation_data)
    print("--- Simulation complete ---")
    # Select just the columns you want to show
columns_to_show = [
    'p', 
    'Original_Size_N (bits)', 
    'H(p)', 
    'Theoretical_Size (N*H(p))', 
    'Actual_Compressed_Size (bits)', 
    'Theoretical_Ratio (1/H(p))',
    'Actual_Ratio (N/Actual_Size)'
]

# Get the sample data
sample_df = simulation_data.iloc[[0, 1, 2, 23, 24, 25, -3, -2, -1]]

# Generate the LaTeX code
# index=False removes the 0, 1, 2... row numbers
# float_format="%.2f" rounds all floats to 2 decimal places
latex_table_string = sample_df[columns_to_show].to_latex(index=False, float_format="%.2f")

# Print the code to your console
print("\n--- LaTeX Table Code ---")
print(latex_table_string)