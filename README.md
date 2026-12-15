# Local LLM Hugging Face Pipeline (`Qwen2.5-0.5B-Instruct`)

A beginner-friendly Python toolkit demonstrating how to download, quantize, and run a Small Language Model (`Qwen/Qwen2.5-0.5B-Instruct`) locally using Hugging Face `transformers` and `uv`.

---

## Project Structure

- **`model.py`** — Downloads model weights and tokenizer files from Hugging Face into `downloaded_model/`.
- **`run_model.py`** — Loads the downloaded model and runs interactive local chat inference (works on CPU and GPU).
- **`quantize.py`** — Quantizes the model to 4-bit precision using `bitsandbytes` and saves it to `quantized_model/` *(NVIDIA CUDA GPU required)*.

---

## Hardware & Software Requirements

### Software
- **OS:** Windows 10/11, Linux, or macOS
- **Python:** 3.10 – 3.12
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`

### Hardware per Script
| Script | Minimum RAM | GPU Requirement | Disk Space |
| :--- | :--- | :--- | :--- |
| `model.py` | 4 GB | None (CPU works) | ~1.5 GB |
| `run_model.py` | 8 GB | None (CPU works; GPU optional) | ~1.5 GB |
| `quantize.py` | 8 GB | **NVIDIA GPU with CUDA (4 GB+ VRAM)** | ~2.0 GB |

> **Note for CPU-Only Machines (e.g., 8 GB RAM without NVIDIA GPU):** Run `model.py` and `run_model.py`. Skip `quantize.py`, as `bitsandbytes` 4-bit quantization requires CUDA.

---

## Setup & Usage (with `uv`)

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/local-llm-hf-pipeline.git
cd local-llm-hf-pipeline
