import json
import random

# --- DATA POOLS ---
suspects = [
    "Mr. Green", "Prof. Plum", "Mrs. Peacock", "Col. Mustard", "Miss Scarlet",
    "Dr. Black", "Lady Grey", "Count Victor", "Madame Rose", "General Rust"
]

locations = [
    "the Library", "the Billiard Room", "the Conservatory", "the Kitchen", 
    "the Study", "the Ballroom", "the Cellar", "the Garden", "the Attic"
]

# The Logic: Clue -> Implies -> Suspect
# We create "Signature Items" for each suspect to make the logic consistent
signatures = {
    "Mr. Green": ["Green Tie", "Emerald Ring", "Green Fabric"],
    "Prof. Plum": ["Broken Glasses", "Purple Ink", "Rare Book"],
    "Mrs. Peacock": ["Peacock Feather", "Blue Fan", "Silver Mirror"],
    "Col. Mustard": ["Military Medal", "Yellow Glove", "Revolver Shell"],
    "Miss Scarlet": ["Red Scarf", "Ruby Earring", "Red Lipstick"],
    "Dr. Black": ["Surgical Mask", "Black Notebook", "Stethoscope"],
    "Lady Grey": ["Earl Grey Tea", "Grey Silk", "Lace Handkerchief"],
    "Count Victor": ["Cane with Bat Head", "Velvet Cape", "Monocle"],
    "Madame Rose": ["Crystal Ball", "Tarot Card", "Dried Rose"],
    "General Rust": ["Rusted Key", "Old Map", "Iron Shaving"]
}

def generate_bank(num_cases=50):
    case_bank = []
    
    for i in range(num_cases):
        # 1. Pick a Culprit
        suspect = random.choice(suspects)
        
        # 2. Pick a Location
        loc = random.choice(locations)
        
        # 3. Pick a Signature Clue (The "Needle")
        clue = random.choice(signatures[suspect])
        
        # 4. Construct the Entry
        case = {
            "id": i,
            "suspect": suspect,
            "location": loc,
            "clue": clue,
            # The logic explaining WHY this clue solves it
            "solution_logic": f"The {clue} belongs to {suspect}." 
        }
        case_bank.append(case)
        
    return case_bank

# --- EXECUTE ---
if __name__ == "__main__":
    bank = generate_bank(50)
    
    with open("case_bank.json", "w") as f:
        json.dump(bank, f, indent=2)
        
    print(f"Success! Generated {len(bank)} cases in 'case_bank.json'.")
    print(f"Example Case: {bank[0]}")