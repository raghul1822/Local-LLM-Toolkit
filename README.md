# Local LLM Hugging Face Pipeline (`Qwen2.5-1.5B-Instruct`)

## Description

This project shows how to run a small language model on your own computer. You download the model once from Hugging Face, then chat with it locally without an API key or any further internet connection.

The project has three scripts:

- **`model.py`** downloads the model.
- **`run_model.py`** loads the model on your CPU and lets you chat with it.
- **`quantize.py`** compresses the model to 4-bit precision on an NVIDIA GPU, which reduces its memory use.

It is built for beginners learning local LLM inference with Hugging Face `transformers` and `uv`. The model is [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), which has about 1.5 billion parameters.

---

## Project Structure

- **`model.py`**: Downloads the model weights and tokenizer files into `downloaded_model/`.
- **`run_model.py`**: Loads `downloaded_model/` and runs an interactive chat in the terminal.
- **`quantize.py`**: Quantizes the model to 4-bit precision with `bitsandbytes` and saves it to `quantized_model/`. Requires an NVIDIA GPU.
- **`pyproject.toml`**: Lists the project's dependencies. `uv` reads this file.
- **`.gitignore`**: Keeps the downloaded and quantized model folders out of Git.

---

## Requirements

### Hardware

| Script | Minimum RAM | GPU | Disk space |
| :--- | :--- | :--- | :--- |
| `model.py` | 4 GB | Not needed | About 3 GB free |
| `run_model.py` | 8 GB recommended | Not needed (runs on CPU) | About 3 GB (the downloaded model) |
| `quantize.py` | 8 GB | **NVIDIA GPU with CUDA, 4 GB+ VRAM** | About 4 GB (original and 4-bit copies) |

- `model.py` needs an internet connection, but only for the download.
- Answers on CPU are slower than on a GPU. Taking several seconds per answer is normal.
- On an 8 GB RAM laptop without an NVIDIA GPU, run `model.py` and `run_model.py`. Skip `quantize.py`.

### Software

| Script | What you need |
| :--- | :--- |
| `model.py` | Git, `uv`, Python 3.11 or 3.12 (`uv` can install it), internet connection |
| `run_model.py` | Everything above, plus the model downloaded by `model.py` |
| `quantize.py` | Everything above, plus an NVIDIA GPU driver, a CUDA-enabled PyTorch, and the `gpu` extra (`bitsandbytes`) |

**Operating systems:**
- **Windows 10/11:** Works for `model.py` and `run_model.py`. For `quantize.py`, see the note below.
- **Linux:** Works for all three scripts if you have an NVIDIA GPU.
- **macOS:** Works for `model.py` and `run_model.py`. `quantize.py` does not run, because `bitsandbytes` needs CUDA, which macOS does not support.
- **Windows with WSL 2 (Ubuntu):** Works like Linux. To use the GPU from WSL, install the NVIDIA driver on Windows, not inside WSL.

**Windows GPU note:** The standard PyTorch install on Windows is CPU-only. To run `quantize.py`, install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/). Then check that it works:
```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```
This should print `True`. You can also run `nvidia-smi` to confirm the GPU is detected.

---

## Setup and Running

### Step 1: Install `uv`

`uv` manages Python and the project's packages. Install it once:

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **macOS / Linux / WSL:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Close and reopen your terminal, then check the install with `uv --version`.

### Step 2: Clone the repository

```bash
git clone https://github.com/<your-username>/local-llm-hf-pipeline.git
cd local-llm-hf-pipeline
```

### Step 3: Install the dependencies

```bash
uv sync
```

This creates a `.venv` folder and installs the packages listed in `pyproject.toml`. You only need to run it once, or again after the dependencies change.

If you plan to run `quantize.py`, install the GPU extra as well:

```bash
uv sync --extra gpu
```

### Step 4: Download the model

```bash
uv run python model.py
```

This downloads about 3 GB of model files into `downloaded_model/`. It takes a few minutes on a typical connection. You only need to do it once. When it finishes, the terminal prints `Done. Model saved in: downloaded_model`.

### Step 5: Chat with the model

```bash
uv run python run_model.py
```

The script loads the model (this can take a minute), then shows a prompt:

```
Ask something:
```

Type a question and press Enter. The model answers in up to 200 tokens (roughly 150 words). Type `quit` to exit.

### Step 6 (optional): Quantize to 4-bit

This step needs an NVIDIA GPU and the `gpu` extra from Step 3.

```bash
uv run --extra gpu python quantize.py
```

The script:
1. Checks that a CUDA GPU is available. If not, it stops with an error.
2. Loads the model in 4-bit precision and saves it to `quantized_model/`.
3. Frees GPU memory, reloads the quantized model, and asks you for a question.

`run_model.py` loads the original model from `downloaded_model/`, not the quantized copy.

---

## Troubleshooting

- **`uv: command not found`**: Close and reopen the terminal after installing `uv`.
- **`quantize.py` says CUDA is required**: Run `nvidia-smi` to check the GPU driver. On Windows, check that you installed a CUDA build of PyTorch (see the Windows GPU note above).
- **Out of memory when loading the model**: Close other large applications. The model needs about 3 GB of RAM on its own.
- **Slow answers**: This is expected on CPU. Lower `max_new_tokens` in `run_model.py` to get shorter answers faster.

---

## License

The code in this repository is released under the [MIT License](LICENSE). The Qwen2.5 model weights are licensed by Qwen under Apache 2.0.