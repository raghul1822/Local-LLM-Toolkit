from huggingface_hub import snapshot_download

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
save_folder = "downloaded_model"

print(f"Downloading {model_name}...")

snapshot_download(
    repo_id=model_name,
    local_dir=save_folder,
    ignore_patterns=["*.gguf", "*.onnx", "*.msgpack", "*.h5"],
)

print("Done. Model saved in:", save_folder)
