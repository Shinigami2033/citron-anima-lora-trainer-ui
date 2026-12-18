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
> - Adds a **Captioning** tab: draft tags with the WD tagger, then optional refinement by a local vision LLM (e.g. Qwen via llama.cpp) following your own instruction file.
> - Pins `torchvision` / `torchaudio` to versions matching `torch==2.9.1` in the RTX 5000 setup scripts (an unpinned `torchaudio` broke sd-scripts imports).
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
- Optional, for the Captioning tab: ~1.2 GB for the WD tagger model, and an
  OpenAI-compatible server with a vision model for the refinement step (see [Captioning](#captioning))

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
├── captioning.py                    # WD tagger + vision-LLM caption refinement
├── requirements.txt                 # App deps: gradio, toml, onnx, onnxruntime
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
│   ├── anima/
│   │   ├── dit/               # anima-preview.safetensors  (4.18 GB)
│   │   ├── text_encoder/      # qwen_3_06b_base.safetensors (1.19 GB)
│   │   └── vae/               # qwen_image_vae.safetensors  (254 MB)
│   └── wd14_tagger/           # WD tagger model (downloaded on first use, ~1.2 GB)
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

## Captioning

The **Captioning** tab creates and improves the `.txt` caption files of a dataset
folder (the same folder you train with). It has two independent steps:

**Step 1 · WD Tagger (draft tags)**
Runs the WD tagger from sd-scripts ([SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3), CPU via onnxruntime)
on all images of the folder and writes one `.txt` per image with the same base name.
The model is downloaded once to `models/wd14_tagger/` on first use.

- Images that already have a `.txt` are **skipped** by default. Tick
  *Overwrite existing .txt files* to re-tag them.
- *Tag threshold*: lower = more tags (more mistakes), higher = fewer, safer tags.

**Step 2 · Vision LLM refinement**
For every image that has a `.txt`, the image, its current tags and your
instruction file are sent to an OpenAI-compatible vision model (tested with
Qwen on a llama.cpp server with a multimodal projector). The answer replaces the `.txt`.

Setup:

| Environment variable | Purpose |
|---|---|
| `LLAMA_BASE_URL` | Server URL, e.g. `http://localhost:8080/v1` (can also be changed in the UI) |
| `LLAMA_API_KEY` | API key of the server. Only read from the environment, never stored in `config.json` or logs |

- **Instruction file:** a Markdown file with your captioning rules (default
  `documentation/anweisung.md`, *not included in this repository* — write your own).
  The placeholder `[@TRIGGER]` is replaced with the trigger word from the UI.
  The model should answer with the caption as a single line, ideally inside a
  code block.
- **Character notes (optional):** facts about *this* character and dataset, sent
  with every image. Use up to four short parts: *Identity (never tag)* – permanent
  features such as hair, eyes, skin, marks (mention anything that could be mistaken
  for clothing, and what the character does *not* have, e.g. "NO wings");
  *Always tag when visible* – exceptions: subtle permanent features the LoRA does
  not learn well on its own (e.g. `gradient skin`), tagged in every image where they
  are visible so you can also use the tag in your prompt; *Outfit (tag when visible)* –
  the usual clothes as a comma-separated list of Danbooru tags (the model copies your
  wording); *Dataset* – what kind of images the folder contains (e.g. 3D game
  screenshots, German subtitles, other characters partly visible).
  An example is shown in the UI under *How to write character notes*. Notes are
  not saved – keep them in a text file next to your dataset.
- **Tag list (on by default):** *Give Qwen the tagger tag list* adds the ~8,100
  general tags of the WD tagger to the instruction, so Qwen picks the closest known
  tag (e.g. `v` instead of `v pose`) instead of inventing one. The server reads the
  list once per run: the first image takes about 1-2 minutes longer.
- **Automatic clean-up:** every caption starts with the trigger word, tags are
  lowercased and duplicates are removed; `solo` is replaced by `solo focus` when
  another person is tagged (e.g. `1other`).
- **Tag check:** tags that are not in the WD tagger vocabulary (~10,800 tags) are
  listed per image and summarized at the end of the log. They are *not* removed –
  they may be invented phrases ("slight smile") or just rare valid tags. Use the
  list to improve your instruction file or character notes.
- **Stop** cancels a running tagger or refinement run.

**Backups:** before any `.txt` is overwritten (in step 1 or 2), the original is
kept once as `<name>.txt.bak`. Existing `.bak` files are never overwritten, so the
very first version is always recoverable. sd-scripts ignores `.bak` files.

**Restore:** *↩️ Restore original captions (.bak)* copies every `<name>.txt.bak`
back to `<name>.txt`, e.g. to run the refinement again from the original draft tags
after changing the instruction. The captions before the restore are kept once as
`<name>.txt.prev`. Running the refinement again *without* restoring is also possible:
the model then reviews its own previous captions.

> Check a few captions before training — the LLM can still be wrong. If your
> images show real people, prefer a local model so the images stay on your machine.

---

## Training Workflow

1. Open **http://127.0.0.1:7860**
2. Fill in **Project Name**, **Image Directory**, and **Output Directory** on the **Training** tab.
   Use the **📁 Browse…** buttons to pick the folders (see [Folder Browser](#folder-browser)).
3. Adjust **Network Dim/Alpha, Learning Rate, Epochs, Resolution, Repeats** as needed.
4. Switch to the **Advanced Settings** tab if you want to change optimizer, scheduler, batch size, etc.
5. Click **⚙️ Configure Training** — this validates your dataset (incl. a warning for images that are too small for the training resolution), checks models, estimates steps, and generates the TOML config files.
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
| `_torchaudio.abi3.so: undefined symbol` | `torchaudio` does not match `torch`. Install the matching build, e.g. `pip install torchaudio==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128` |
| Captioning: "LLAMA_API_KEY is not set" | Set the environment variable before starting the app (it is never read from a file) |
| Fine details (skin gradients, patterns) are not learned | Check the *too small* warning in **Configure Training** / the folder browser: images that are upscaled more than 1.5× get blurry. Use larger images that show the detail clearly, and consider *Always tag when visible* in the character notes |
| Captioning: "Server not reachable" | Check the Server URL and that the vision server is running and reachable from where the app runs |

---

## Credits

- Original Colab notebook: [citronlegacy/citron-colab-anima-lora-trainer](https://github.com/citronlegacy/citron-colab-anima-lora-trainer)
- Training backend: [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
- Model: [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)
- WD tagger: [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)
