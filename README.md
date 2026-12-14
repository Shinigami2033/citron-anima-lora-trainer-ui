> [!NOTE]
> **This repository is a community fork of [citronlegacy/citron-anima-lora-trainer-ui](https://github.com/citronlegacy/citron-anima-lora-trainer-ui).**
>
> **Fork maintained by:** [Shinigami2033](https://github.com/Shinigami2033)
>
> **What this fork adds or changes:**
> - Supports a custom local **Anima DiT checkpoint path** in the UI, instead of being limited to the built-in base model list.
> - Automatically detects supported `.safetensors`, `.pt`, and `.bin` checkpoints in `models/anima/dit/` and adds them to the Base Model dropdown.
> - Performs an improved checkpoint compatibility check before training and shows clear warnings for missing or potentially incompatible models.
> - Normalizes entered and generated model/output paths to reduce issues caused by quotes or relative paths.
> - Keeps the last generated configuration in sync when a custom checkpoint is selected, preventing training with mismatched settings.
> - Serves Gradio on `0.0.0.0:7860`, making the UI accessible from other devices on the local network.
> - Adds a built-in **folder browser** (📁 Browse…) for the Image and Output Directory, so you no longer have to type paths by hand.
> - Pins **kohya-ss/sd-scripts** to a tested commit in all setup scripts, so fresh installs are not broken by upstream changes.
>
> The original project remains the upstream source for this fork. The main application and standard setup scripts are kept compatible with the original workflow.

# Anima LoRA Trainer — Local Gradio UI

> **The first local GUI for training LoRA adapters on the [Anima](https://huggingface.co/circlestone-labs/Anima) diffusion model.**  
> Simple by design. Runs on less than 6 GB VRAM with default settings.

A lightweight Gradio web app that wraps [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) to make local Anima LoRA training accessible without writing a single line of code or using Google Colab.

**Key features:**
- 🖥️ Local — no Colab, no cloud, no time limits
- 🎛️ Simple UI — basic settings on one tab, advanced on another
- 💾 Low VRAM — train with under 6 GB using default settings
- 📋 Config persistence — all settings saved and reloaded automatically
- 📡 Live log streaming — watch training progress in real time

## Acknowledgements

Shout out to [Aitrepreneur](https://www.youtube.com/@Aitrepreneur)! Thanks for mentioning my app in your YouTube videos. Years ago, your videos helped get me started with AI, so it’s an honor to be mentioned by you.

---

## Requirements

- Python 3.10
- NVIDIA GPU with CUDA (required — CPU training is not supported)
- `git` in PATH
- `wget` (Linux) or `curl` (Windows) for model downloads
- ~6 GB free disk space for models + ~2 GB for sd-scripts dependencies

---

## Quick Start

### Linux / macOS

```bash
# RTX 5000-series (5070, 5080, 5090) — uses torch==2.9.1+cu128 (sm_120)
bash setup_for_linux_rtx5000.sh

# All other GPUs (RTX 3000/4000 series, etc.)
bash setup_for_linux.sh

# 2. Launch the app (same for both)
bash run_linux.sh
```

### Windows

```bat
REM RTX 5000-series (5070, 5080, 5090) — uses torch==2.9.1+cu128 (sm_120)
setup_for_windows_rtx5000.bat

REM All other GPUs (RTX 3000/4000 series, etc.)
setup_for_windows.bat

REM Launch the app (same for both)
run_windows.bat
```

> **RTX 5070/5080/5090 users:** The standard setup script may install a PyTorch
> build that lacks `sm_120` kernel support, causing `no kernel image` errors at
> runtime. Always use the `_rtx5000` script for these GPUs.

Open your browser at **http://127.0.0.1:7860**

### sd-scripts version

The setup scripts clone [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
and check out a fixed, tested commit (`SD_SCRIPTS_COMMIT` at the top of each
setup script). To upgrade, change that value in all four setup scripts, delete
the `sd-scripts/` folder and run the setup again. An existing `sd-scripts/`
folder is kept as it is (no re-clone, no checkout).

---

## Project Structure

```
local_anima_trainer_gradio/
├── app.py                           # Gradio UI and training orchestrator
├── requirements.txt                 # Gradio + toml (app deps only)
├── setup_for_linux.sh               # One-time setup — Linux/macOS (RTX 3000/4000 series)
├── setup_for_linux_rtx5000.sh       # One-time setup — Linux/macOS (RTX 5070/5080/5090)
├── setup_for_windows.bat            # One-time setup — Windows (RTX 3000/4000 series)
├── setup_for_windows_rtx5000.bat    # One-time setup — Windows (RTX 5070/5080/5090)
├── run_linux.sh                     # Launch app (Linux/macOS)
├── run_windows.bat                  # Launch app (Windows)
│
├── sd-scripts/                # kohya-ss/sd-scripts (cloned by setup, pinned commit)
├── datasets/                  # Your training datasets, one subfolder per dataset
├── output/                    # Trained LoRA files, one subfolder per project
├── models/
│   └── anima/
│       ├── dit/               # anima-preview.safetensors  (4.18 GB)
│       ├── text_encoder/      # qwen_3_06b_base.safetensors (1.19 GB)
│       └── vae/               # qwen_image_vae.safetensors  (254 MB)
├── configs/                   # Auto-generated TOML configs (per run)
├── logs/                      # Training logs (one file per run)
└── config.json                # Persistent UI settings (auto-saved)
```

---

## Dataset Format

Flat directory — no nested subfolders:

```
my_dataset/
  image001.png
  image001.txt    ← caption (comma-separated tags)
  image002.jpg
  image002.txt
  image003.webp
  image003.txt
```

Supported image formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.gif`

Example caption:
```
mycharname, 1girl, long blonde hair, blue eyes, high quality, detailed
```

---

## Training Workflow

1. Open **http://127.0.0.1:7860**
2. Fill in **Project Name**, **Image Directory**, and **Output Directory** on the **Training** tab.
   Use the **📁 Browse…** buttons to pick the folders (see [Folder Browser](#folder-browser)).
3. Adjust **Network Dim/Alpha, Learning Rate, Epochs, Resolution, Repeats** as needed.
4. Switch to the **Advanced Settings** tab if you want to change optimizer, scheduler, batch size, etc.
5. Click **⚙️ Configure Training** — this validates your dataset, checks models, estimates steps, and generates the TOML config files.
6. Click **🚀 Start Training** — logs stream live into the Training Log box.
7. Trained LoRA (`.safetensors`) is saved to your Output Directory.

### Folder Browser

Next to **Image Directory** and **Output Directory** there is a **📁 Browse…**
button. It opens a small folder browser directly below the field:

- Click a subfolder to open it, **⬆ Up** goes back one level.
- **✓ Use this folder** puts the current folder into the field.
- Type a name into the *New folder name* field and click **➕ Create** to create a subfolder, e.g. for a new dataset or project.
- For the Image Directory it shows how many images the current folder contains
  and how many of them are missing a `.txt` caption.

The Image Directory browser is limited to `datasets/`, the Output Directory
browser to `output/` (both inside the app folder). Put your datasets into
`datasets/<name>/` to select them with one click. You can still type any other
path into the fields by hand.

> A web browser cannot pass local folder paths to the app for security reasons,
> which is why the folders are browsed on the machine running the app. This also
> works when you open the UI from another device on your network.

### Custom config

If you have a pre-existing training TOML, paste its path into the
**Override Training Config Path** field before clicking Start Training.
Leave it blank to use the last generated config.

---

## Settings Persistence

All settings (hyperparameters, paths, GPU selection) are automatically saved
to `config.json` when you click **Configure Training** and reloaded the next
time you launch the app.

---

## Advanced Settings Reference

| Setting | Default | Notes |
|---|---|---|
| Optimizer | AdamW8bit | 8-bit Adam saves VRAM |
| LR Scheduler | cosine_with_restarts | |
| LR Warmup Steps | 100 | |
| Batch Size | 1 | Increase if VRAM allows |
| Gradient Accumulation | 1 | Effective batch = batch × accum |
| Mixed Precision | bf16 | Requires Ampere+ (RTX 30xx/40xx) |
| Gradient Checkpointing | ✓ | Saves VRAM at cost of speed |
| Cache Latents | ✓ | Caches encoded images to disk |
| Cache Text Encoder | ✓ | Caches text embeddings to disk |
| Save Every N Epochs | 1 | Saves checkpoint each epoch |
| Keep Last N Checkpoints | 4 | Older checkpoints auto-deleted |
| Seed | 42 | |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| CUDA OOM | Lower `Network Dim` (try 8) and/or `Resolution` (try 512) |
| NaN loss | Lower the learning rate; ensure PyTorch ≥ 2.5 |
| "No images found" | Verify images are not named `.txt` only |
| `accelerate` not found | Make sure you're running via the `run_*.sh/bat` script |
| Model missing | Re-run `setup_for_linux.sh` / `setup_for_windows.bat` |

---

## Credits

- Original Colab notebook: [citronlegacy/citron-colab-anima-lora-trainer](https://github.com/citronlegacy/citron-colab-anima-lora-trainer)
- Training backend: [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
- Model: [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)
