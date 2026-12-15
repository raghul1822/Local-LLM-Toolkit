import os
import gc
import torch

os.environ["USE_HUB_KERNELS"] = "NO"

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

model_folder = "downloaded_model"
quantized_folder = "quantized_model"

# 1. Verify CUDA GPU availability
if not torch.cuda.is_available():
    raise RuntimeError("BitsAndBytes 4-bit quantization requires an NVIDIA GPU with CUDA.")

print("Loading and quantizing model to 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(model_folder)
model = AutoModelForCausalLM.from_pretrained(
    model_folder,
    quantization_config=bnb_config,
    device_map="auto",  # Required for proper GPU placement
)

print("Saving quantized model...")
model.save_pretrained(quantized_folder)
tokenizer.save_pretrained(quantized_folder)

# 2. Free VRAM before reloading from disk
del model
gc.collect()
torch.cuda.empty_cache()

print("Loading quantized model for inference...")
chat = pipeline(
    "text-generation",
    model=quantized_folder,
    tokenizer=tokenizer,
    device_map="auto",
)

question = input("Ask something: ")
messages = [{"role": "user", "content": question}]

result = chat(messages, max_new_tokens=200)
answer = result[0]["generated_text"][-1]["content"]

print("\nAnswer:", answer)
