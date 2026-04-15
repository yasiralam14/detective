import json
from vllm import LLM, SamplingParams

# --- CONFIGURATION ---
INPUT_FILE = "case_bank.json"  # Your source file
OUTPUT_FILE = "enriched_cases.json" # The result file
MODEL_PATH = "Qwen/Qwen2.5-32B-Instruct-AWQ"

def main():
    # 1. Load the raw data
    with open(INPUT_FILE, "r") as f:
        raw_cases = json.load(f)

    print(f"Loaded {len(raw_cases)} cases. Initializing LLM...")

    # 2. Initialize vLLM
    llm = LLM(
        model=MODEL_PATH,
        quantization="awq",
        gpu_memory_utilization=0.9,
        max_model_len=4096
    )
    sampling_params = SamplingParams(temperature=0.7, max_tokens=150)

    prompts = []
    for case in raw_cases:
        sys_prompt = "You are a creative writer for a mystery game. You need to expand a simple case into a detailed narrative element."
        
        user_content = f"""
        Here is the basic case info:
        Suspect: {case['suspect']}
        Location: {case['location']}
        Clue: {case['clue']}

        Please generate two things:
        1. A specific crime (e.g., "the theft of the Royal Map").
        2. A visual detail for the clue (e.g., "They are thick, circular frames with a crack in the left lens.").

        Respond in strict JSON format like this:
        {{
            "crime": "...",
            "clue_detail": "..."
        }}
        """
        
        full_prompt = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        prompts.append(full_prompt)

    print("Enriching data (generating crime and clue details)...")
    outputs = llm.generate(prompts, sampling_params)

    enriched_data = []
    
    for i, output in enumerate(outputs):
        raw_case = raw_cases[i]
        generated_text = output.outputs[0].text.strip()

        new_crime = "the mysterious incident"
        new_detail = f"It is a suspicious {raw_case['clue']}."
        
        try:
            clean_json = generated_text.replace("```json", "").replace("```", "").strip()
            gen_data = json.loads(clean_json)
            new_crime = gen_data.get("crime", new_crime)
            new_detail = gen_data.get("clue_detail", new_detail)
        except json.JSONDecodeError:
            print(f"Warning: Could not parse JSON for case {raw_case['id']}. Using defaults.")

        new_case = {
            "id": raw_case["id"],
            "suspect": raw_case["suspect"],
            "location": raw_case["location"].replace("the ", ""),
            "crime": new_crime,
            "clue": raw_case["clue"],
            "clue_detail": new_detail,
            "logic": raw_case["solution_logic"]
        }
        enriched_data.append(new_case)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(enriched_data, f, indent=2)

    print(f"Success! Converted {len(enriched_data)} cases to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()