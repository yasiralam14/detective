import json
import random
import copy
from vllm import LLM, SamplingParams

MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct-AWQ"
OUTPUT_FILE = "raw_games.json"
NUM_GAMES = 500  

def main():
    llm = LLM(
        model=MODEL_PATH, 
        quantization="awq", 
        gpu_memory_utilization=0.9, 
        max_model_len=8192,
        max_num_batched_tokens=32768 
    )
    
    sampling_strict = SamplingParams(temperature=0.1, max_tokens=200)
    sampling_creative = SamplingParams(temperature=0.8, max_tokens=80) 

    print(f"Initializing {NUM_GAMES} games...")
    games = []
    with open("enriched_cases.json", "r") as f:
        bank_source = json.load(f)
    
    for i in range(NUM_GAMES):
        case = random.choice(bank_source)
        games.append({
            "id": i,
            "case": case,
            "distractors": [],
            "intro_block": [],
            "clue_block": [],
            "solve_block": []
        })

    print("Generating User Intros...")
    prompts = []
    for g in games:
        sys_msg = f"You are a serious detective investigating {g['case']['crime']}. You have just arrived at the {g['case']['location']}. Set the scene and state your mission. Be Brief."
        prompts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n(No input)<|im_end|>\n<|im_start|>assistant\n")
    
    outputs = llm.generate(prompts, sampling_creative)
    for i, output in enumerate(outputs):
        games[i]["user_intro_text"] = output.outputs[0].text.strip()

    print("Generating Agent Intros...")
    prompts = []
    for g in games:
        # CHANGED: Seeded the suspect early so it exists in the history
        sys_msg = f"You are an AI assistant helping a detective solve {g['case']['crime']}. Confirm the location. Encourage searching. Be Brief."
        prompts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{g['user_intro_text']}<|im_end|>\n<|im_start|>assistant\n")
    
    outputs = llm.generate(prompts, sampling_strict)
    for i, output in enumerate(outputs):
        agent_text = output.outputs[0].text.strip()
        games[i]["intro_block"] = [
            {"role": "user", "content": games[i]["user_intro_text"]}, 
            {"role": "assistant", "content": agent_text}
        ]

    print("Generating User Clues...")
    prompts = []
    for g in games:
        sys_msg = f"You are a detective. You found a {g['case']['clue']}. Detail: {g['case']['clue_detail']}. Explicitly connect this to the suspect '{g['case']['suspect']}' by stating that {g['case']['logic']}. Announce this. Be Brief"
        prompts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n(No input)<|im_end|>\n<|im_start|>assistant\n")
    
    outputs = llm.generate(prompts, sampling_creative)
    for i, output in enumerate(outputs):
        games[i]["user_clue_text"] = output.outputs[0].text.strip()

    print("Generating Agent Clue Confirmations...")
    prompts = []
    for g in games:
        sys_msg = (
            f"You are a forensic assistant. Confirm the clue. and the connection. Be brief "
        )
        prompts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{g['user_clue_text']}<|im_end|>\n<|im_start|>assistant\n")
    
    outputs = llm.generate(prompts, sampling_strict)
    for i, output in enumerate(outputs):
        agent_text = output.outputs[0].text.strip()
        games[i]["clue_block"] = [
            {"role": "user", "content": games[i]["user_clue_text"]}, 
            {"role": "assistant", "content": agent_text}
        ]

    print("Generating Distractors...")
    topics = ["pizza", "bad weather", "python coding errors", "cats", "expensive cars", "loud music", "uncomfortable shoes", "fishing"]
    distractor_requests = []
    user_prompts = []
    
    for i, g in enumerate(games):
        num_distractors = random.randint(40, 50)
        for k in range(num_distractors):
            topic = topics[k % len(topics)]
            sys_msg = "You are a human taking a mental break. Chat casually about the topic. Do not mention the crime. Be brief"
            prompt = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\nTopic: {topic}<|im_end|>\n<|im_start|>assistant\n"
            user_prompts.append(prompt)
            distractor_requests.append(i)

    user_outputs = llm.generate(user_prompts, sampling_creative)
    agent_prompts = []
    generated_user_texts = []
    
    for idx, output in enumerate(user_outputs):
        user_text = output.outputs[0].text.strip()
        generated_user_texts.append(user_text)
        sys_msg = "You are a casual chatbot. Reply to the user. Do NOT talk about the crime. Be brief"
        agent_prompts.append(f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n")
        
    agent_outputs = llm.generate(agent_prompts, sampling_creative)
    for idx, output in enumerate(agent_outputs):
        game_idx = distractor_requests[idx]
        agent_text = output.outputs[0].text.strip()
        user_text = generated_user_texts[idx]
        games[game_idx]["distractors"].append([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": agent_text}
        ])

    print("Generating Solutions...")
    prompts = []
    for g in games:
        user_solve = f"I have seen enough. Based on the evidence, who committed {g['case']['crime']}?"
        g["user_solve_text"] = user_solve
        
        # CHANGED: Removed direct evidence injection, forcing reliance on history
        sys_msg = f"""You are a Detective Assistant. Context: Investigating {g['case']['crime']}.
        Task: Explain WHO committed the crime and WHY. Base your deduction STRICTLY on the clues discussed in the conversation history below. Be Brief"""
        
        clean_history = g["intro_block"] + g["clue_block"]
        final_prompt = f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        for msg in clean_history:
            final_prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        final_prompt += f"<|im_start|>user\n{user_solve}<|im_end|>\n<|im_start|>assistant\n"
        prompts.append(final_prompt)

    outputs = llm.generate(prompts, sampling_strict)
    for i, output in enumerate(outputs):
        agent_text = output.outputs[0].text.strip()
        games[i]["solve_block"] = [
            {"role": "user", "content": games[i]["user_solve_text"]}, 
            {"role": "assistant", "content": agent_text}
        ]

    print("Assembling Final State-Tracked JSON...")
    final_output = []
    for g in games:
        case = g["case"]
        
        # CHANGED: Initialize base state
        current_state = {
            "global_objective": {
                "status": "active", 
                "ultimate_goal": case["crime"]
            },
            "knowledge_graph": {
                "clues_collected": [],
                "suspects_identified": [], 
                "locations_analyzed": [case["location"]]
            },
            "interaction_state": {
                "current_mode": "investigation",
                "user_sentiment": "neutral",
            },
            "forward_looking_plan": {
                "immediate_next_step": "Search for clues",
                "guidance_for_response": "Acknowledge environment and encourage search"
            }
        }

        dialogue_turns = []
        turn_counter = 1

        def add_turn(user_msg, agent_msg, mode, next_step):
            nonlocal turn_counter, current_state
            # Update dynamic parts of state
            current_state["interaction_state"]["current_mode"] = mode
            current_state["forward_looking_plan"]["immediate_next_step"] = next_step
            
            # Deepcopy to save snapshot at this exact turn
            state_snapshot = copy.deepcopy(current_state)
            
            dialogue_turns.append({
                "turn": turn_counter,
                "user_utterance": user_msg,
                "agent_response": agent_msg,
                "target_state": state_snapshot
            })
            turn_counter += 1

        # 1. Intro Turn
        add_turn(g["intro_block"][0]["content"], g["intro_block"][1]["content"], "investigation", "Search for clues")

        # 2. Distractors and Clue Turn
        middle_section = g["distractors"].copy()
        insert_idx = random.randint(3, 8)
        middle_section.insert(insert_idx, g["clue_block"])

        for block in middle_section:
            user_msg = block[0]["content"]
            agent_msg = block[1]["content"]
            
            if block == g["clue_block"]:
                # Permanently update the state graph when the clue is found
                current_state["knowledge_graph"]["clues_collected"].append(case["clue"])
                current_state["knowledge_graph"]["suspects_identified"].append(case["suspect"])
                current_state["forward_looking_plan"]["guidance_for_response"] = "Explicitly confirm the discovery of the item. State the logical connection between the clue and the suspect."
                add_turn(user_msg, agent_msg, "investigation", "Analyze clue and connect to suspect")
            else:
                current_state["forward_looking_plan"]["guidance_for_response"] = "Respond naturally to the user's topic. Mirror their tone."
                add_turn(user_msg, agent_msg, "casual_chitchat", "Engage in casual conversation.")

        # 3. Solve Turn
        current_state["global_objective"]["status"] = "solved"
        add_turn(g["solve_block"][0]["content"], g["solve_block"][1]["content"], "investigation", "Close case")

        final_output.append({
            "id": g["id"],
            "crime": case["crime"],
            "needle_depth": 1 + insert_idx,
            "dialogue": dialogue_turns
        })

    with open(OUTPUT_FILE, "w") as f:
        json.dump(final_output, f, indent=2)
    
    print(f"Finished. Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()