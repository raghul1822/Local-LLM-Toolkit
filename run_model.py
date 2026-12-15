import os

# Avoid Windows symlink/kernel warnings
os.environ["USE_HUB_KERNELS"] = "NO"

from transformers import pipeline

save_folder = "downloaded_model"

print("Loading model onto CPU...")
chat = pipeline(
    "text-generation",
    model=save_folder,
    device="cpu",
    torch_dtype="auto",  # Uses native bfloat16 (~3 GB RAM for 1.5B) instead of float32 (~6 GB)
    model_kwargs={"low_cpu_mem_usage": True},  # Prevents RAM spikes during loading
)

print("Model loaded. Type 'quit' to exit.\n")

while True:
    question = input("Ask something: ").strip()
    if question.lower() in {"quit", "exit"}:
        break
    if not question:
        continue

    messages = [{"role": "user", "content": question}]

    print("Generating...")
    result = chat(
        messages,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
    )

    answer = result[0]["generated_text"][-1]["content"]
    print("\nAnswer:", answer, "\n")