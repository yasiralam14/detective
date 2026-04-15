import pandas as pd
import json

def analyze_sequence_lengths(file_path):
    # Load JSON data
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Convert to Pandas DataFrame
    df = pd.DataFrame(data)

    # Combine x and y, then calculate word count by splitting on whitespace
    df['total_words'] = (df['x'] + " " + df['y']).apply(lambda text: len(str(text).split()))

    # Calculate estimated tokens (conservative 1.5x multiplier)
    df['estimated_tokens'] = df['total_words'] * 1.5

    # Print summary statistics, including the 90th, 95th, and 99th percentiles
    print("--- Word Count Statistics ---")
    print(df['total_words'].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]))
    
    print("\n--- Estimated Token Count Statistics (Words * 1.5) ---")
    print(df['estimated_tokens'].describe(percentiles=[0.5, 0.75, 0.90, 0.95, 0.99]))

# Usage
analyze_sequence_lengths('clean_sft_pairs.json')