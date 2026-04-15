import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

base_model_id = "Qwen/Qwen3-8B"
checkpoint_path = "/home/salam4/detective/qwen-state-tracker-finetuned/checkpoint-2836"

tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

base_model.resize_token_embeddings(len(tokenizer))

print("Loading adapter...")
model = PeftModel.from_pretrained(base_model, checkpoint_path)
model.eval()

prompt = "<|user_start|>\nYeah, nothing ruins a good day like a pair of uncomfortable shoes. I swear, I can try on the most stylish pair, and within an hour, my feet are begging for mercy. It's like they forget to consider how the shoe feels all day long. I always end up going back to my trusty, comfy go-tos when that happens!\n<|user_end|>\n<|state_start|>\n{\"global_objective\": {\"status\": \"active\", \"ultimate_goal\": \"the theft of the ancient Scriptorium Codex\"}, \"knowledge_graph\": {\"clues_collected\": [\"Purple Ink\"], \"suspects_identified\": [\"Prof. Plum\"], \"locations_analyzed\": [\"Billiard Room\"]}, \"interaction_state\": {\"current_mode\": \"investigation\", \"user_sentiment\": \"neutral\"}, \"forward_looking_plan\": {\"immediate_next_step\": \"Analyze clue and connect to suspect\", \"guidance_for_response\": \"Explicitly confirm the discovery of the item. State the logical connection between the clue and the suspect.\"}}\n<|state_end|>"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("Generating...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256, # Adjust as needed
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )

# 7. Print the result
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
print("\n--- Output ---")
print(generated_text)