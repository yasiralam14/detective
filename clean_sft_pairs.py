import json
import re

def clean_synthetic_data(input_file, output_file, threshold_pct=0.01):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_points = len(data)
    non_ascii_regex = re.compile(r'[^\x00-\x7F]+') 
    
    affected_indices = set()
    
    for i, item in enumerate(data):
        if non_ascii_regex.search(item.get('x', '')) or non_ascii_regex.search(item.get('y', '')):
            affected_indices.add(i)

    affected_count = len(affected_indices)
    print(f"Total points: {total_points}")
    print(f"Affected points: {affected_count} ({(affected_count/total_points)*100:.2f}%)")

    cleaned_data = []

    if affected_count == 0:
        print("No non-English/JSON characters found.")
        return

    if (affected_count / total_points) <= threshold_pct:
        print("Action: Deleting affected rows.")
        print(f"The number of affected rows = {affected_count}")
        cleaned_data = [item for i, item in enumerate(data) if i not in affected_indices]
    else:
        print("Action: Stripping non-English/JSON characters from text.")
        for item in data:
            clean_x = non_ascii_regex.sub('', item.get('x', ''))
            clean_y = non_ascii_regex.sub('', item.get('y', ''))
            cleaned_data.append({'x': clean_x, 'y': clean_y})

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
        
    print(f"Saved clean dataset to {output_file}")
    
    
clean_synthetic_data('sft_pairs.json', 'clean_sft_pairs.json', threshold_pct=0.01)