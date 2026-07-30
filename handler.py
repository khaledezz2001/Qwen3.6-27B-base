import runpod
import os
import re
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ===============================
# MODEL CONFIG
# ===============================
MODEL_PATH = "/app/models/Qwen3.6-27B"

tokenizer = None
llm = None

def strip_thinking(text):
    """Remove <think>...</think> blocks from model output."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL)
    return text.strip()

def handler(event):
    try:
        input_data = event.get("input", {})
        
        user_prompt = input_data.get("prompt")
        if not user_prompt:
            return {"error": "Missing 'prompt' in input"}
            
        system_prompt = input_data.get("system_prompt", "You are a helpful assistant.")
        temperature = float(input_data.get("temperature", 0.0))
        max_tokens = int(input_data.get("max_tokens", 4096))
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=1.1,
        )
        
        outputs = llm.generate([prompt], sampling_params)
        
        if not outputs:
            return {"error": "No output generated"}
            
        raw_output = outputs[0].outputs[0].text.strip()
        cleaned_output = strip_thinking(raw_output)
        
        return {"output": cleaned_output}
        
    except Exception as e:
        import traceback
        print(f"[ERROR] {traceback.format_exc()}", flush=True)
        return {"error": str(e)}

if __name__ == '__main__':
    # ===============================
    # LOAD MODEL WITH vLLM
    # ===============================
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    # Note: max_model_len must be set at initialization time for vLLM.
    # It cannot be changed per-request. We take it from the environment variable.
    max_model_len = int(os.environ.get("MAX_MODEL_LEN", "16384"))

    llm = LLM(
        model=MODEL_PATH,
        dtype="float16",
        max_model_len=max_model_len,
        tensor_parallel_size=int(os.environ.get("TP_SIZE", "1")),
        gpu_memory_utilization=0.90,
    )

    print(f"[LOG] Model loaded via vLLM", flush=True)
    runpod.serverless.start({"handler": handler})