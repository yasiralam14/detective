import json

def create_sft_pairs(dataset_path, blueprint_path, output_path):
    # Load the empty/blueprint state for turn 1
    with open(blueprint_path, 'r') as f:
        blueprint_state = json.load(f)

    # Load your main dataset
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)

    sft_pairs = []

    # Assuming dataset is a list of game objects
    for game in dataset:
        # Initialize previous state with the blueprint for the first turn
        previous_state = blueprint_state
        
        for dialogue_turn in game['dialogue']:
            user_utterance = dialogue_turn['user_utterance']
            agent_response = dialogue_turn['agent_response']
            current_state = dialogue_turn['target_state']
            
            # Construct X (User query + Previous state)
            x = f"<|user_start|>\n{user_utterance}\n<|user_end|>\n<|state_start|>\n{json.dumps(previous_state)}\n<|state_end|>"
            
            # Construct Y (Current state + Agent response)
            y = f"<|state_start|>\n{json.dumps(current_state)}\n<|state_start|>\n<|agent_start|>\n{agent_response}\n<|agent_end|>"
            
            sft_pairs.append({
                "x": x,
                "y": y
            })
            
            # Update previous_state for the next turn
            previous_state = current_state

    # Save the generated SFT pairs
    with open(output_path, 'w') as f:
        json.dump(sft_pairs, f, indent=2)

# Usage
create_sft_pairs('raw_games.json', 'model_state.json', 'sft_pairs.json')