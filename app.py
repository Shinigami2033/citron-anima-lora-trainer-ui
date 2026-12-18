"""
Anima LoRA Trainer — Local Gradio UI
"""

import json
import math
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr
import toml
from PIL import Image

import captioning

# ---------------------------------------------------------------------------
# Paths (all relative to the project root where app.py lives)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "config.json"
CONFIGS_DIR = ROOT / "configs"
LOGS_DIR = ROOT / "logs"
MODELS_DIR = ROOT / "models" / "anima"
SD_SCRIPTS_DIR = ROOT / "sd-scripts"

DIT_MODEL = MODELS_DIR / "dit" / "anima-preview.safetensors"
QWEN3_MODEL = MODELS_DIR / "text_encoder" / "qwen_3_06b_base.safetensors"
VAE_MODEL = MODELS_DIR / "vae" / "qwen_image_vae.safetensors"
TRAIN_SCRIPT = SD_SCRIPTS_DIR / "anima_train_network.py"

BASE_MODEL_REGISTRY = {
    "anima-base-v1.0": {
        "filename": "anima-base-v1.0.safetensors",
        "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-base-v1.0.safetensors",
    },
    "anima-preview3-base": {
        "filename": "anima-preview3-base.safetensors",
        "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-preview3-base.safetensors",
    },
    "anima-preview": {
        "filename": "anima-preview.safetensors",
        "url": "https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/diffusion_models/anima-preview.safetensors",
    },
}
def scan_local_dit_models() -> list[str]:
    """Return a list of safetensors filenames found under models/anima/dit."""
    out = []
    try:
        dit_dir = MODELS_DIR / "dit"
        if dit_dir.exists() and dit_dir.is_dir():
            for p in sorted(dit_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in {".safetensors", ".pt", ".bin"}:
                    out.append(p.name)
    except Exception:
        pass
    return out


# Combine registry keys with any local DiT checkpoint filenames found on disk.
BASE_MODEL_CHOICES = sorted(set(list(BASE_MODEL_REGISTRY.keys()) + scan_local_dit_models()))


def normalize_path_value(value) -> str:
    """Convert path-like values to a clean string and strip surrounding quotes."""
    if value is None:
        return ""

    text = str(value).strip()
    if len(text) >= 2 and ((text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'"))):
        text = text[1:-1].strip()
    return text


def get_base_model_spec(base_model: str) -> dict:
    """Return the registry entry for a base model, or a fallback spec for custom names."""
    normalized_model = normalize_path_value(base_model)
    if normalized_model in BASE_MODEL_REGISTRY:
        return BASE_MODEL_REGISTRY[normalized_model]
    return {"filename": f"{normalized_model}.safetensors", "url": None}


def get_dit_model_path(base_model: str, custom_path: str = "") -> Path:
    """Return the local Path for the selected base model's DiT weights."""
    if custom_path and str(custom_path).strip():
        raw_path = normalize_path_value(custom_path)
        path = Path(raw_path)
        return path if path.is_absolute() else (ROOT / path).resolve()

    # If the user selected an existing file name under models/anima/dit, use it directly.
    normalized = normalize_path_value(base_model)
    # If an absolute path was provided (or a relative path from ROOT), prefer that if it exists.
    try:
        cand = Path(normalized)
        if cand.is_absolute() and cand.exists():
            return cand
        # Relative to project root
        cand_root = (ROOT / cand).resolve()
        if cand_root.exists():
            return cand_root
    except Exception:
        pass

    # Check for a filename in the models/dit folder matching the selection
    dit_dir = MODELS_DIR / "dit"
    try:
        file_candidate = dit_dir / normalized
        if file_candidate.exists():
            return file_candidate
        # If user selected a registry key, get its registered filename
        spec = get_base_model_spec(base_model)
        filename = spec.get("filename", f"{normalized}.safetensors")
        return dit_dir / filename
    except Exception:
        # Fallback — construct path from normalized name
        return dit_dir / f"{normalized}.safetensors"


def validate_anima_checkpoint(path: Path) -> tuple[bool, str]:
    """Check whether a safetensors file looks like an Anima DiT checkpoint."""
    if not path.exists():
        return False, f"Checkpoint not found: {path}"

    try:
        from safetensors import safe_open
    except Exception:
        return True, "safetensors support unavailable for preflight validation (skipping strict key checks)"

    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
    except Exception as exc:
        return True, f"Could not inspect checkpoint metadata: {exc} (proceeding without strict validation)"
    
    #keys = set(state.keys())
    required_keys = [
       "x_embedder.proj.1.weight",
       "t_embedder.1.linear_1.weight",
       "llm_adapter.embed.weight",
    ]
    # If all required keys are present, pass strict validation.
    missing = [k for k in required_keys if k not in keys]
    if not missing:
        return True, "Checkpoint looks compatible with the Anima loader"

    # If some keys are missing, don't fail outright: many legit base checkpoints
    # or split-file formats may not expose the exact key names expected here.
    # Return True but include a warning listing missing keys so the user can decide.
    return True, (
        "Warning: checkpoint did not contain all expected Anima DiT keys. "
        f"Missing: {', '.join(missing)}. Proceeding, but training may fail if checkpoint is incompatible."
    )

CONFIGS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Project-local accelerate config — keeps use_cpu=false and mixed_precision=bf16
# scoped to this app only. See configs/accelerate_gpu.yaml to change these.
ACCELERATE_CONFIG = "app_configs/accelerate_gpu.yaml"

# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------
DEFAULTS = {
    # Basic
    "project_name": "my_lora",
    "base_model": "anima-base-v1.0",
    "image_directory": "",
    "output_directory": "",
    "network_dim": 20,
    "network_alpha": 20,
    "learning_rate": 0.0001,
    "max_train_epochs": 10,
    "resolution": 768,
    "repeats": 10,
    "caption_dropout": 0.1,
    "gpu_index": "0",
    "custom_dit_model_path": "",
    # Advanced
    "optimizer_type": "AdamW8bit",
    "lr_scheduler": "cosine_with_restarts",
    "lr_scheduler_num_cycles": 1,
    "lr_warmup_steps": 100,
    "train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "max_grad_norm": 1.0,
    "save_every_n_epochs": 1,
    "save_last_n_epochs": 4,
    "mixed_precision": "bf16",
    "gradient_checkpointing": True,
    "seed": 42,
    "noise_offset": 0.03,
    "multires_noise_discount": 0.3,
    "timestep_sampling": "sigmoid",
    "discrete_flow_shift": 1.0,
    "cache_latents": True,
    "cache_text_encoder_outputs": True,
    "vae_chunk_size": 64,
    "vae_disable_cache": True,
    "num_cpu_threads_per_process": 1,
    # Internal
    "last_train_config": "",
    "last_dataset_config": "",
}

# ---------------------------------------------------------------------------
# Config persistence
# ---------------------------------------------------------------------------

def load_config() -> dict:
    """Load config.json, filling missing keys with defaults."""
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                saved = json.load(f)
            cfg.update({k: v for k, v in saved.items() if k in DEFAULTS})
        except Exception:
            pass
    return cfg


def save_config(cfg: dict):
    """Persist config.json."""
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)


def custom_dit_config_matches(train_cfg_path: str, custom_path: str) -> bool:
    """Return True if the training config already points to the requested custom DiT checkpoint."""
    try:
        cfg = toml.load(train_cfg_path)
        expected = normalize_path_value(cfg.get("pretrained_model_name_or_path", ""))
        actual = normalize_path_value(custom_path)
        return expected == actual
    except Exception:
        return False


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------

def detect_gpus() -> list[str]:
    """Return a list of GPU choices. Falls back to ['0', '1'] if torch unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return ["CPU (no CUDA detected)"]
        choices = []
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            choices.append(f"{i}: {name}")
        return choices if choices else ["0", "1"]
    except ImportError:
        return ["0", "1"]


GPU_CHOICES = detect_gpus()


def gpu_index_from_choice(choice: str) -> str:
    """Extract the numeric GPU index from a dropdown choice string."""
    if not choice:
        return "0"
    return str(choice).split(":")[0].strip()


# ---------------------------------------------------------------------------
# Dataset validation
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


MAX_UPSCALE = 1.5  # warn when sd-scripts has to enlarge an image more than this


def find_small_images(image_dir, resolution) -> list[tuple[str, int, int, float]]:
    """Images that must be upscaled more than MAX_UPSCALE to reach the training resolution.

    sd-scripts scales every image (bucketing) to about resolution x resolution pixels in area,
    so small images become blurry and fine details (skin gradients, patterns) get lost.
    """
    target_area = float(resolution) ** 2
    small = []
    for f in Path(image_dir).iterdir():
        if not (f.is_file() and f.suffix.lower() in IMAGE_EXTS):
            continue
        try:
            with Image.open(f) as im:
                w, h = im.size
        except OSError:
            continue
        factor = math.sqrt(target_area / (w * h))
        if factor > MAX_UPSCALE:
            small.append((f.name, w, h, factor))
    return sorted(small, key=lambda item: -item[3])


def validate_dataset(image_dir: str) -> tuple[int, list[str], list[str]]:
    """
    Returns (image_count, missing_captions, warnings).
    Raises FileNotFoundError if directory doesn't exist.
    """
    p = Path(image_dir)
    if not p.exists():
        raise FileNotFoundError(f"Directory not found: {image_dir}")
    if not p.is_dir():
        raise NotADirectoryError(f"Not a directory: {image_dir}")

    all_files = list(p.iterdir())
    image_files = [f for f in all_files if f.suffix.lower() in IMAGE_EXTS and f.is_file()]
    txt_basenames = {f.stem for f in all_files if f.suffix.lower() == ".txt" and f.is_file()}

    missing = [f.name for f in image_files if f.stem not in txt_basenames]
    warnings = []

    if not image_files:
        warnings.append("No image files found in directory.")
    if missing:
        warnings.append(f"{len(missing)} image(s) are missing caption (.txt) files.")

    return len(image_files), missing, warnings


# ---------------------------------------------------------------------------
# Folder picker (browse server-side folders from the browser)
# ---------------------------------------------------------------------------
# A browser cannot hand absolute folder paths to the server, so instead the UI
# lists folders below a fixed root directory and lets the user click through.

DATASETS_DIR = ROOT / "datasets"
OUTPUT_DIR = ROOT / "output"

_INVALID_FOLDER_CHARS = set('/\\:*?"<>|')


def _picker_resolve(root: Path, path_value) -> Path:
    """Return path_value as an existing directory inside root, else root itself."""
    root = root.resolve()
    text = normalize_path_value(path_value)
    if text:
        try:
            p = Path(text)
            if not p.is_absolute():
                p = ROOT / p
            p = p.resolve()
            if p.is_dir() and p.is_relative_to(root):
                return p
        except (OSError, ValueError):
            pass
    return root


def _picker_subfolders(directory: Path) -> list[str]:
    try:
        names = [c.name for c in directory.iterdir() if c.is_dir() and not c.name.startswith(".")]
    except OSError:
        return []
    return sorted(names, key=str.lower)


def _picker_view(root: Path, directory: Path, count_images: bool, note: str = ""):
    """Return (state, info markdown, radio update) for the given directory."""
    root = root.resolve()
    rel = directory.relative_to(root).as_posix()
    shown = root.name if rel == "." else f"{root.name}/{rel}"
    lines = [f"📂 `{shown}`"]
    if count_images:
        try:
            n, missing, _ = validate_dataset(str(directory))
            line = f"🖼️ {n} image(s)"
            if missing:
                line += f", {len(missing)} without .txt caption"
            resolution = int(load_config().get("resolution", 768))
            small = find_small_images(directory, resolution) if n else []
            if small:
                line += f", ⚠️ {len(small)} too small for {resolution} px training"
            lines.append(line)
        except OSError:
            pass
    subfolders = _picker_subfolders(directory)
    if not subfolders:
        lines.append("_no subfolders_")
    if note:
        lines.append(note)
    return str(directory), " · ".join(lines), gr.update(choices=subfolders, value=None)


# ---------------------------------------------------------------------------
# Captioning (WD tagger + Qwen refinement), logic lives in captioning.py
# ---------------------------------------------------------------------------

INSTRUCTION_FILE = ROOT / "documentation" / "anweisung.md"
WD_TAGGER_MODEL_DIR = ROOT / "models" / "wd14_tagger"

_PROGRESS_LINE = re.compile(r"\d+%\|")


def _stream_log(lines, max_lines: int = 500):
    """Turn a generator of log lines into growing log text; tqdm progress lines replace each other."""
    log: list[str] = []
    try:
        for line in lines:
            if _PROGRESS_LINE.search(line) and log and _PROGRESS_LINE.search(log[-1]):
                log[-1] = line
            else:
                log.append(line)
            yield "\n".join(log[-max_lines:])
    except Exception as e:
        log.append(f"❌ {e}")
        yield "\n".join(log[-max_lines:])


def run_wd_tagger_ui(folder, overwrite, threshold):
    yield from _stream_log(captioning.run_wd_tagger(
        folder, SD_SCRIPTS_DIR, WD_TAGGER_MODEL_DIR,
        overwrite=bool(overwrite), general_threshold=float(threshold),
    ))


def refine_captions_ui(folder, trigger, instruction_path, base_url, character_notes, use_tag_list=True):
    def lines():
        tag_list = None
        if use_tag_list:
            tag_list = captioning.load_tag_list(WD_TAGGER_MODEL_DIR)
            if tag_list is None:
                yield "ℹ️ Tag list not available: run the WD tagger once to download it. Continuing without it."
        yield from captioning.refine_captions(
            folder, instruction_path, trigger, base_url,
            character_notes=character_notes,
            known_tags=captioning.load_known_tags(WD_TAGGER_MODEL_DIR),
            tag_list=tag_list,
        )
    yield from _stream_log(lines())


def restore_captions_ui(folder):
    yield from _stream_log(captioning.restore_backups(folder))


CHARACTER_NOTES_HELP = """
**What are character notes for?**
The instruction file is the same for every dataset. Character notes tell the model what is special about
*this* character, so it does not tag identity features or confuse them with clothing. They are sent with
every image and take priority over the draft tags. They are not saved, so keep your notes somewhere
(e.g. a text file next to your dataset) and paste them in again for the next run.

**How to write them** – short, plain English, one part per line, each starting with its label:

- **Identity (never tag):** permanent features that belong to the trigger word – hair, eyes, skin, marks,
  tattoos, body. Mention features the model could mistake for clothing (e.g. a dark skin gradient on the
  legs looks like pantyhose). If other characters in your images have wings, tails, halos etc., also say
  what your character does **not** have (e.g. "She has NO wings and NO halo").
- **Always tag when visible:** exceptions to the identity rule – permanent features you want in the captions,
  as Danbooru tags with a short description. Use this for subtle features the LoRA does not learn well on
  its own (e.g. a skin gradient): the tag connects them to a word you can use in your prompt, and the
  model learns from every image where they are visible.
- **Outfit (tag when visible):** the character's usual clothes and accessories **as a comma-separated list of
  Danbooru tags** (singular form). The model copies your wording, so write `crop top, black shirt, ribbed shirt`,
  not "black ribbed crop top". It only tags the items that are visible in each image.
- **Dataset hints:** what kind of images the folder contains (e.g. "all images are 3D game screenshots",
  "screenshots contain German subtitles", "one image is a 2D fan illustration", "some images show other
  characters only partly at the edge, e.g. a black wing").

**Example**
```
Identity (never tag): long black hair in a folded ponytail, yellow eyes, grey marks on the left cheek,
She has NO wings.
Always tag when visible: gradient skin (dark gradient from the knees down to the feet; skin, NOT pantyhose).
Outfit (tag when visible): crop top, black shirt, ribbed shirt, shoulder cutout, long sleeves, metal collar,
chain, black gloves, denim shorts, cutoffs, black belt, anklet.
Dataset: most images are 3D game screenshots ("3d"); many have German subtitles ("subtitled").
Some images show another character only partly (e.g. a black wing at the edge): "1other, solo focus".
```
Keep it to the facts that matter – long notes make every request slower and can distract the model.
"""


FOLDER_PICKER_CSS = """
.dir-row { align-items: flex-end !important; background: var(--block-background-fill) !important; }
.dir-row .browse-btn {
    margin: 0 10px 10px 0 !important;
    align-self: flex-end !important;
    height: 41px !important;
}
.restore-row { background: var(--block-background-fill) !important; padding: 8px 10px !important;
    align-items: center !important; gap: 12px !important; }
.restore-row p { margin: 0 !important; font-size: var(--text-sm); color: var(--body-text-color-subdued); }
.folder-picker {
    margin: 0 10px 10px 10px !important;
    padding: 8px 12px !important;
    gap: 6px !important;
    border: 1px solid var(--border-color-primary) !important;
    border-left: 3px solid var(--color-accent) !important;
    border-radius: var(--radius-md) !important;
    background: var(--background-fill-secondary) !important;
}
.folder-picker .picker-info p { margin: 0 !important; font-size: var(--text-sm); }
.folder-picker .picker-folders label { padding: 2px 10px !important; font-size: var(--text-sm) !important; }
.folder-picker .picker-row { align-items: center !important; gap: 6px !important; flex-wrap: wrap !important; }
.folder-picker .picker-row input { padding: 4px 8px !important; font-size: var(--text-sm) !important; }
"""


def folder_picker(target: gr.Textbox, browse_btn: gr.Button, root: Path, count_images: bool = False) -> None:
    """Render a collapsible folder browser below `target`, restricted to `root`."""
    root = root.resolve()
    current = gr.State(str(root))

    with gr.Column(visible=False, elem_classes="folder-picker") as panel:
        info = gr.Markdown(elem_classes="picker-info")
        folders = gr.Radio(
            choices=[], value=None, show_label=False, container=False,
            elem_classes="picker-folders",
        )
        with gr.Row(elem_classes="picker-row"):
            up_btn = gr.Button("⬆ Up", size="sm", scale=0, min_width=60)
            use_btn = gr.Button("✓ Use this folder", variant="primary", size="sm", scale=0, min_width=130)
            close_btn = gr.Button("✕ Close", size="sm", scale=0, min_width=70)
            new_name = gr.Textbox(
                placeholder="New folder name", show_label=False, container=False,
                max_lines=1, scale=1, min_width=140,
            )
            create_btn = gr.Button("➕ Create", size="sm", scale=0, min_width=90)

    def open_picker(value):
        root.mkdir(parents=True, exist_ok=True)
        return (*_picker_view(root, _picker_resolve(root, value), count_images), gr.update(visible=True))

    def enter_folder(cur, name):
        if not name:
            return gr.skip(), gr.skip(), gr.skip()
        return _picker_view(root, _picker_resolve(root, Path(cur) / name), count_images)

    def go_up(cur):
        directory = _picker_resolve(root, cur)
        if directory != root:
            directory = directory.parent
        return _picker_view(root, directory, count_images)

    def create_folder(cur, name):
        directory = _picker_resolve(root, cur)
        name = (name or "").strip()
        if not name or name in {".", ".."} or any(ch in _INVALID_FOLDER_CHARS for ch in name):
            note = '⚠️ Invalid folder name. Do not use / \\ : * ? " < > |'
            return (*_picker_view(root, directory, count_images, note), gr.skip())
        try:
            (directory / name).mkdir(exist_ok=True)
        except OSError as e:
            return (*_picker_view(root, directory, count_images, f"⚠️ Could not create folder: {e}"), gr.skip())
        return (*_picker_view(root, directory / name, count_images, f"✓ Folder `{name}` ready."), "")

    browse_btn.click(open_picker, inputs=[target], outputs=[current, info, folders, panel])
    folders.input(enter_folder, inputs=[current, folders], outputs=[current, info, folders])
    up_btn.click(go_up, inputs=[current], outputs=[current, info, folders])
    create_btn.click(create_folder, inputs=[current, new_name], outputs=[current, info, folders, new_name])
    use_btn.click(lambda cur: (cur, gr.update(visible=False)), inputs=[current], outputs=[target, panel])
    close_btn.click(lambda: gr.update(visible=False), outputs=[panel])


# ---------------------------------------------------------------------------
# TOML config generation (ported directly from the notebook)
# ---------------------------------------------------------------------------

def create_training_config(
    project_name, output_dir, dit_model_path, qwen3_model_path, vae_model_path,
    network_dim=20, network_alpha=20, learning_rate=1e-4, max_train_epochs=10,
    optimizer_type="AdamW8bit", lr_scheduler="cosine_with_restarts",
    lr_scheduler_num_cycles=1, lr_warmup_steps=100,
    train_batch_size=1, gradient_accumulation_steps=1, max_grad_norm=1.0,
    save_every_n_epochs=1, save_last_n_epochs=4,
    mixed_precision="bf16", gradient_checkpointing=True,
    seed=42, noise_offset=0.03, multires_noise_discount=0.3,
    timestep_sampling="sigmoid", discrete_flow_shift=1.0,
    cache_latents=True, cache_text_encoder_outputs=True,
    vae_chunk_size=64, vae_disable_cache=True,
) -> str:
    """Generate training TOML and return its path."""
    os.makedirs(output_dir, exist_ok=True)
    current_date = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    config_path = CONFIGS_DIR / f"{project_name}_training_{current_date}.toml"

    normalized_dit_model_path = str(dit_model_path) if isinstance(dit_model_path, Path) else normalize_path_value(dit_model_path)
    normalized_qwen3_model_path = str(qwen3_model_path) if isinstance(qwen3_model_path, Path) else normalize_path_value(qwen3_model_path)
    normalized_vae_model_path = str(vae_model_path) if isinstance(vae_model_path, Path) else normalize_path_value(vae_model_path)
    normalized_output_dir = normalize_path_value(output_dir)

    training_config = {
        "pretrained_model_name_or_path": normalized_dit_model_path,
        "qwen3": normalized_qwen3_model_path,
        "vae": normalized_vae_model_path,
        "network_module": "networks.lora_anima",
        "network_dim": int(network_dim),
        "network_alpha": int(network_alpha),
        "network_train_unet_only": True,
        "learning_rate": float(learning_rate),
        "optimizer_type": optimizer_type,
        "optimizer_args": ["weight_decay=0.1", "betas=[0.9, 0.99]"],
        "lr_scheduler": lr_scheduler,
        "lr_scheduler_num_cycles": int(lr_scheduler_num_cycles),
        "lr_warmup_steps": int(lr_warmup_steps),
        "max_train_epochs": int(max_train_epochs),
        "train_batch_size": int(train_batch_size),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "max_grad_norm": float(max_grad_norm),
        "seed": int(seed),
        "timestep_sampling": timestep_sampling,
        "discrete_flow_shift": float(discrete_flow_shift),
        "qwen3_max_token_length": 512,
        "t5_max_token_length": 512,
        "mixed_precision": mixed_precision,
        "gradient_checkpointing": bool(gradient_checkpointing),
        "cache_latents": bool(cache_latents),
        "cache_text_encoder_outputs": bool(cache_text_encoder_outputs),
        "vae_chunk_size": int(vae_chunk_size),
        "vae_disable_cache": bool(vae_disable_cache),
        "output_dir": normalized_output_dir,
        "output_name": project_name,
        "save_model_as": "safetensors",
        "save_precision": "bf16",
        "save_every_n_epochs": int(save_every_n_epochs),
        "save_last_n_epochs": int(save_last_n_epochs),
        "shuffle_caption": False,
        "caption_extension": ".txt",
        "noise_offset": float(noise_offset),
        "multires_noise_discount": float(multires_noise_discount),
        "training_comment": f"Anima LoRA - {datetime.now().strftime('%Y-%m-%d')}",
    }

    with open(config_path, "w") as f:
        toml.dump(training_config, f)

    return str(config_path)


def create_dataset_config(
    project_name, image_dir, resolution=768, repeats=5, caption_dropout_rate=0.1
) -> str:
    """Generate dataset TOML and return its path."""
    current_date = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    config_path = CONFIGS_DIR / f"{project_name}_dataset_{current_date}.toml"

    dataset_config = {
        "general": {
            "resolution": int(resolution),
            "enable_bucket": True,
            "bucket_no_upscale": False,
            "bucket_reso_steps": 64,
            "min_bucket_reso": 256,
            "max_bucket_reso": 4096,
        },
        "datasets": [
            {
                "resolution": int(resolution),
                "subsets": [
                    {
                        "num_repeats": int(repeats),
                        "image_dir": str(image_dir),
                        "caption_extension": ".txt",
                        "caption_dropout_rate": float(caption_dropout_rate),
                    }
                ],
            }
        ],
    }

    with open(config_path, "w") as f:
        toml.dump(dataset_config, f)

    return str(config_path)


# ---------------------------------------------------------------------------
# Configure Training handler
# ---------------------------------------------------------------------------

def configure_training(
    project_name, base_model, custom_dit_model_path, image_directory, output_directory,
    network_dim, network_alpha, learning_rate, max_train_epochs,
    resolution, repeats, caption_dropout, gpu_index_choice,
    # advanced
    optimizer_type, lr_scheduler, lr_scheduler_num_cycles, lr_warmup_steps,
    train_batch_size, gradient_accumulation_steps, max_grad_norm,
    save_every_n_epochs, save_last_n_epochs, mixed_precision,
    gradient_checkpointing, seed, noise_offset, multires_noise_discount,
    timestep_sampling, discrete_flow_shift,
    cache_latents, cache_text_encoder_outputs, vae_chunk_size, vae_disable_cache,
    num_cpu_threads_per_process,
) -> tuple[str, str, str]:
    """
    Validate dataset, generate TOML configs, save settings to config.json.
    Returns (status_message, last_train_config_path, last_dataset_config_path).
    """
    lines = []

    # --- Validate inputs ---
    if not project_name.strip():
        return "❌ Project name cannot be empty.", "", ""
    if not image_directory.strip():
        return "❌ Image directory cannot be empty.", "", ""
    if not output_directory.strip():
        return "❌ Output directory cannot be empty.", "", ""

    lines.append(f"Project:          {project_name}")
    lines.append(f"Image directory:  {image_directory}")
    lines.append(f"Output directory: {output_directory}")
    lines.append("")

    # --- Validate dataset ---
    try:
        n_images, missing, warnings = validate_dataset(image_directory)
    except (FileNotFoundError, NotADirectoryError) as e:
        return f"❌ {e}", "", ""

    lines.append(f"Images found:     {n_images}")
    if missing:
        lines.append(f"⚠ Missing captions ({len(missing)}):")
        for m in missing[:20]:
            lines.append(f"    • {m}")
        if len(missing) > 20:
            lines.append(f"    … and {len(missing) - 20} more")
    else:
        lines.append("✓ All images have caption files.")

    for w in warnings:
        lines.append(f"⚠ {w}")

    small = find_small_images(image_directory, resolution)
    if small:
        lines.append(
            f"⚠ {len(small)} image(s) are small for {int(resolution)} px training and get upscaled "
            f"more than {MAX_UPSCALE}x (blurry, fine details get lost). Replace them with larger images:"
        )
        for name, w, h, factor in small[:20]:
            lines.append(f"    • {name} ({w}x{h}, upscaled {factor:.1f}x)")
        if len(small) > 20:
            lines.append(f"    … and {len(small) - 20} more")

    if n_images == 0:
        lines.append("")
        lines.append("❌ Cannot configure — no images found.")
        return "\n".join(lines), "", ""

    # --- Step estimate ---
    batch = max(int(train_batch_size), 1)
    grad = max(int(gradient_accumulation_steps), 1)
    spe = math.ceil((n_images * int(repeats)) / (batch * grad))
    total = spe * int(max_train_epochs)
    lines.append("")
    lines.append("── Step Estimate ─────────────────────────────────────")
    lines.append(f"  Steps per epoch: {spe}  ({n_images} imgs × {repeats} repeats)")
    lines.append(f"  Total steps:     {total}  ({spe} × {max_train_epochs} epochs)")
    lines.append("──────────────────────────────────────────────────────")

    # --- Validate models ---
    lines.append("")
    lines.append("Checking models...")
    missing_models = []
    custom_path = normalize_path_value(custom_dit_model_path)
    if custom_path:
        dit_model = get_dit_model_path(base_model, custom_path)
        if dit_model.exists():
            lines.append(f"  ✓ DiT (custom path): {dit_model}")
        else:
            lines.append(f"  ✗ Custom DiT checkpoint not found: {dit_model}")
            lines.append("      Please check the custom path and try again.")
            return "\n".join(lines), "", ""
    else:
        base_model_spec = get_base_model_spec(base_model)
        dit_model = get_dit_model_path(base_model, custom_path)
        if dit_model.exists():
            lines.append(f"  ✓ DiT: {dit_model}")
        else:
            lines.append(f"  ℹ DiT: {dit_model}")
            lines.append(f"      (will auto-download when training starts)")

    for label, path in [("Qwen3", QWEN3_MODEL), ("VAE", VAE_MODEL)]:
        if Path(path).exists():
            lines.append(f"  ✓ {label}: {path}")
        else:
            lines.append(f"  ✗ {label} missing: {path}")
            missing_models.append(label)
    if missing_models:
        lines.append("")
        lines.append(f"❌ Missing models: {', '.join(missing_models)}")
        lines.append("Run setup_for_linux.sh / setup_for_windows.bat to download them.")
        return "\n".join(lines), "", ""

    if dit_model.exists():
        compatible, message = validate_anima_checkpoint(dit_model)
        if not compatible:
            lines.append("")
            lines.append(f"❌ Incompatible DiT checkpoint: {message}")
            lines.append("Use an Anima-compatible base checkpoint (for example one from the official Anima repository).")
            return "\n".join(lines), "", ""
        lines.append(f"  ✓ DiT compatibility: {message}")
    else:
        lines.append(f"  ℹ DiT checkpoint will be downloaded or used later: {dit_model}")

    # --- Generate configs ---
    lines.append("")
    lines.append("Generating TOML configs...")
    try:
        train_cfg = create_training_config(
            project_name=project_name,
            output_dir=output_directory,
            dit_model_path=dit_model,
            qwen3_model_path=QWEN3_MODEL,
            vae_model_path=VAE_MODEL,
            network_dim=network_dim,
            network_alpha=network_alpha,
            learning_rate=learning_rate,
            max_train_epochs=max_train_epochs,
            optimizer_type=optimizer_type,
            lr_scheduler=lr_scheduler,
            lr_scheduler_num_cycles=lr_scheduler_num_cycles,
            lr_warmup_steps=lr_warmup_steps,
            train_batch_size=train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_grad_norm=max_grad_norm,
            save_every_n_epochs=save_every_n_epochs,
            save_last_n_epochs=save_last_n_epochs,
            mixed_precision=mixed_precision,
            gradient_checkpointing=gradient_checkpointing,
            seed=seed,
            noise_offset=noise_offset,
            multires_noise_discount=multires_noise_discount,
            timestep_sampling=timestep_sampling,
            discrete_flow_shift=discrete_flow_shift,
            cache_latents=cache_latents,
            cache_text_encoder_outputs=cache_text_encoder_outputs,
            vae_chunk_size=vae_chunk_size,
            vae_disable_cache=vae_disable_cache,
        )
        dataset_cfg = create_dataset_config(
            project_name=project_name,
            image_dir=image_directory,
            resolution=resolution,
            repeats=repeats,
            caption_dropout_rate=caption_dropout,
        )
    except Exception as e:
        lines.append(f"❌ Failed to generate configs: {e}")
        return "\n".join(lines), "", ""

    lines.append(f"  ✓ Training config: {train_cfg}")
    lines.append(f"  ✓ Dataset  config: {dataset_cfg}")

    # --- Save all settings to config.json ---
    cfg = {
        "project_name": project_name,
        "base_model": base_model,
        "custom_dit_model_path": normalize_path_value(custom_dit_model_path),
        "image_directory": image_directory,
        "output_directory": output_directory,
        "network_dim": int(network_dim),
        "network_alpha": int(network_alpha),
        "learning_rate": float(learning_rate),
        "max_train_epochs": int(max_train_epochs),
        "resolution": int(resolution),
        "repeats": int(repeats),
        "caption_dropout": float(caption_dropout),
        "gpu_index": gpu_index_from_choice(gpu_index_choice),
        "optimizer_type": optimizer_type,
        "lr_scheduler": lr_scheduler,
        "lr_scheduler_num_cycles": int(lr_scheduler_num_cycles),
        "lr_warmup_steps": int(lr_warmup_steps),
        "train_batch_size": int(train_batch_size),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "max_grad_norm": float(max_grad_norm),
        "save_every_n_epochs": int(save_every_n_epochs),
        "save_last_n_epochs": int(save_last_n_epochs),
        "mixed_precision": mixed_precision,
        "gradient_checkpointing": bool(gradient_checkpointing),
        "seed": int(seed),
        "noise_offset": float(noise_offset),
        "multires_noise_discount": float(multires_noise_discount),
        "timestep_sampling": timestep_sampling,
        "discrete_flow_shift": float(discrete_flow_shift),
        "cache_latents": bool(cache_latents),
        "cache_text_encoder_outputs": bool(cache_text_encoder_outputs),
        "vae_chunk_size": int(vae_chunk_size),
        "vae_disable_cache": bool(vae_disable_cache),
        "num_cpu_threads_per_process": int(num_cpu_threads_per_process),
        "last_train_config": train_cfg,
        "last_dataset_config": dataset_cfg,
    }
    save_config(cfg)

    lines.append("")
    lines.append("✓ Configuration complete — ready to train.")
    return "\n".join(lines), train_cfg, dataset_cfg


# ---------------------------------------------------------------------------
# Training runner (generator — streams logs live to Gradio)
# ---------------------------------------------------------------------------

def start_training(
    custom_config_path: str,
    gpu_index_choice: str,
    num_cpu_threads_per_process: int,
    base_model: str,
    custom_dit_model_path: str,
):
    """
    Generator: yields growing log text as training runs.
    Uses last generated configs unless custom_config_path is provided.
    Saves log to ./logs/
    """
    log_lines: list[str] = []

    def emit(line: str):
        log_lines.append(line)
        return "\n".join(log_lines)

    # --- Auto-download DiT model if needed ---
    custom_path = normalize_path_value(custom_dit_model_path)
    dit_model = get_dit_model_path(base_model, custom_path)
    if custom_path:
        if not dit_model.exists():
            yield emit(f"❌ Custom DiT checkpoint not found: {dit_model}")
            yield emit("   Please fix the path to your local checkpoint and try again.")
            return
        yield emit(f"Using custom DiT checkpoint: {dit_model}")
    elif not dit_model.exists():
        base_model_spec = get_base_model_spec(base_model)
        url = base_model_spec.get("url")
        if not url:
            yield emit(f"❌ No download URL registered for base model '{base_model}'.")
            yield emit(f"   Add it to the base-model registry in app.py or place the checkpoint at {dit_model}.")
            return
        yield emit(f"⏳ Downloading base model '{base_model}'...")
        yield emit(f"   This may take a few minutes. Future runs will skip this step.")
        yield emit(f"   Destination: {dit_model}")
        yield emit("")
        os.makedirs(dit_model.parent, exist_ok=True)
        try:
            dl_proc = subprocess.Popen(
                ["wget", "-c", "--show-progress", "-O", str(dit_model), url],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
            )
            for line in iter(dl_proc.stdout.readline, ""):
                yield emit(line.rstrip("\n"))
            dl_proc.wait()
            if dl_proc.returncode != 0:
                yield emit(f"❌ Download failed (exit code {dl_proc.returncode})")
                return
            yield emit(f"✓ Base model downloaded successfully.")
            yield emit("")
        except FileNotFoundError:
            yield emit("❌ 'wget' not found. Install wget and try again.")
            return

    # --- Resolve config paths ---
    saved_cfg = load_config()

    train_cfg = custom_config_path.strip() if custom_config_path.strip() else saved_cfg.get("last_train_config", "")
    dataset_cfg = saved_cfg.get("last_dataset_config", "")

    if custom_path and not custom_config_path.strip() and train_cfg:
        if not custom_dit_config_matches(train_cfg, custom_path):
            yield emit("❌ Provided custom DiT path does not match the last generated training config.")
            yield emit("   Please click Configure Training again before starting training.")
            return

    if not train_cfg:
        yield emit("❌ No training config found. Run 'Configure Training' first, or provide a config path.")
        return
    if not Path(train_cfg).exists():
        yield emit(f"❌ Training config not found: {train_cfg}")
        return
    if not dataset_cfg:
        yield emit("❌ No dataset config found. Run 'Configure Training' first.")
        return
    if not Path(dataset_cfg).exists():
        yield emit(f"❌ Dataset config not found: {dataset_cfg}")
        return

    # --- Validate sd-scripts ---
    if not TRAIN_SCRIPT.exists():
        yield emit(f"❌ Training script not found: {TRAIN_SCRIPT}\nRun setup_for_linux.sh / setup_for_windows.bat first.")
        return

    # --- Validate GPU ---
    gpu_idx = gpu_index_from_choice(gpu_index_choice)
    yield emit(f"Using GPU index: {gpu_idx}")

    # --- Build accelerate command ---
    threads = max(int(num_cpu_threads_per_process), 1)
    cmd = [
        "accelerate", "launch",
        "--config_file", str(ACCELERATE_CONFIG),
        "--num_cpu_threads_per_process", str(threads),
        "--gpu_ids", gpu_idx,
        str(TRAIN_SCRIPT),
        "--config_file", train_cfg,
        "--dataset_config", dataset_cfg,
    ]

    yield emit(f"Command: {' '.join(shlex.quote(c) for c in cmd)}")
    yield emit("")

    # --- Set up log file ---
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    project_name = saved_cfg.get("project_name", "run")
    log_file_path = LOGS_DIR / f"{project_name}_{timestamp}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_idx
    env["PYTHONUNBUFFERED"] = "1"

    # --- Launch subprocess ---
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            env=env,
            cwd=str(ROOT),
            encoding="utf-8",
            errors="ignore",
        )
    except FileNotFoundError:
        yield emit("❌ 'accelerate' not found. Make sure the venv is activated and accelerate is installed.")
        return

    # --- Stream output ---
    with open(log_file_path, "w", encoding="utf-8", errors="ignore") as log_f:
        log_f.write(f"Command: {' '.join(cmd)}\n")
        log_f.write(f"Started: {datetime.now().isoformat()}\n\n")

        for line in iter(process.stdout.readline, ""):
            line = line.rstrip("\n")
            log_f.write(line + "\n")
            log_f.flush()
            yield emit(line)

    exit_code = process.wait()

    if exit_code == 0:
        yield emit(f"\n✓ Training completed successfully!\nLoRA saved to: {saved_cfg.get('output_directory', 'output dir')}\nLog saved to: {log_file_path}")
    else:
        yield emit(f"\n✗ Training failed (exit code: {exit_code})\nLog saved to: {log_file_path}")
        # OOM hint
        try:
            result = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=5)
            tail = "\n".join(result.stdout.splitlines()[-40:])
            if any(t in tail for t in ("Out of memory", "Killed process", "oom_reaper", "OOM")):
                yield emit("\n💡 OOM detected in kernel log. Try: network_dim=8 and/or resolution=512")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    cfg = load_config()

    # Resolve saved GPU choice label
    saved_gpu_idx = str(cfg.get("gpu_index", "0"))
    default_gpu = next(
        (c for c in GPU_CHOICES if c.startswith(saved_gpu_idx + ":")),
        GPU_CHOICES[0] if GPU_CHOICES else "0",
    )

    with gr.Blocks(title="Anima LoRA Trainer", css=FOLDER_PICKER_CSS) as demo:
        gr.Markdown(
            """# 🍋 Citron's Anima LoRA Trainer

    Super Simple Gradio UI for training LoRA adapters on the <a href="https://huggingface.co/circlestone-labs/Anima" target="_blank" rel="noopener noreferrer">Anima</a> diffusion model using <a href="https://github.com/kohya-ss/sd-scripts" target="_blank" rel="noopener noreferrer">kohya-ss/sd-scripts</a>.

    🚀 Runs on ~6 GB VRAM with default settings. 

    Created by <a href="https://x.com/Citron_Legacy" target="_blank" rel="noopener noreferrer">Citron Legacy</a>  Please check out the <a href="https://github.com/citronlegacy/citron-anima-lora-trainer-ui" target="_blank" rel="noopener noreferrer">Code in Git</a>
    """
        )

        # ── Shared state for last-generated config paths ──────────────────
        last_train_cfg = gr.State(cfg.get("last_train_config", ""))
        last_dataset_cfg = gr.State(cfg.get("last_dataset_config", ""))

        with gr.Tabs():

            # ================================================================
            # TAB 1 — Training
            # ================================================================
            with gr.Tab("Training"):

                with gr.Group():
                    gr.Markdown("### Project & Paths")
                    with gr.Row():
                        project_name = gr.Textbox(
                            label="Project Name",
                            value=cfg["project_name"],
                            placeholder="my_lora",
                        )
                        gpu_dropdown = gr.Dropdown(
                            label="GPU",
                            choices=GPU_CHOICES,
                            value=default_gpu,
                        )
                    with gr.Row():
                        base_model_dropdown = gr.Dropdown(
                            label="Base Model",
                            choices=BASE_MODEL_CHOICES,
                            value=cfg.get("base_model", "anima-base-v1.0"),
                            info="Select an Anima-compatible base model. Shows registry entries and any checkpoints found in models/anima/dit/.",
                        )
                    custom_dit_model_path = gr.Textbox(
                        label="Custom DiT Path (optional)",
                        value=cfg.get("custom_dit_model_path", ""),
                        placeholder="/path/to/your_model.safetensors",
                        info="Use this for a local checkpoint that is not in the built-in list. The UI will use this file instead of the selected registry entry.",
                    )
                    with gr.Row(elem_classes="dir-row"):
                        image_directory = gr.Textbox(
                            label="Image Directory (flat folder with images + .txt captions)",
                            value=cfg["image_directory"],
                            placeholder="Click 'Browse…' to pick a folder in datasets/",
                            max_lines=1,
                            scale=1,
                        )
                        image_browse_btn = gr.Button(
                            "📁 Browse…", size="sm", scale=0, min_width=100, elem_classes="browse-btn",
                        )
                    folder_picker(image_directory, image_browse_btn, DATASETS_DIR, count_images=True)

                    with gr.Row(elem_classes="dir-row"):
                        output_directory = gr.Textbox(
                            label="Output Directory (where trained LoRA is saved)",
                            value=cfg["output_directory"],
                            placeholder="Click 'Browse…' to pick a folder in output/",
                            max_lines=1,
                            scale=1,
                        )
                        output_browse_btn = gr.Button(
                            "📁 Browse…", size="sm", scale=0, min_width=100, elem_classes="browse-btn",
                        )
                    folder_picker(output_directory, output_browse_btn, OUTPUT_DIR)

                with gr.Group():
                    gr.Markdown("### Network")
                    with gr.Row():
                        network_dim = gr.Number(
                            label="Network Dim",
                            value=cfg["network_dim"],
                            precision=0,
                            minimum=1,
                        )
                        network_alpha = gr.Number(
                            label="Network Alpha",
                            value=cfg["network_alpha"],
                            precision=0,
                            minimum=1,
                        )
                        learning_rate = gr.Number(
                            label="Learning Rate",
                            value=cfg["learning_rate"],
                        )
                        max_train_epochs = gr.Number(
                            label="Max Epochs",
                            value=cfg["max_train_epochs"],
                            precision=0,
                            minimum=1,
                        )

                with gr.Group():
                    gr.Markdown("### Dataset")
                    with gr.Row():
                        resolution = gr.Number(
                            label="Resolution (px)",
                            value=cfg["resolution"],
                            precision=0,
                            minimum=64,
                        )
                        repeats = gr.Number(
                            label="Repeats",
                            value=cfg["repeats"],
                            precision=0,
                            minimum=1,
                        )
                        caption_dropout = gr.Slider(
                            label="Caption Dropout",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.05,
                            value=cfg["caption_dropout"],
                        )

                gr.Markdown("---")
                gr.Markdown("### Config & Training")

                with gr.Row():
                    configure_btn = gr.Button("⚙️ Configure Training", variant="secondary", size="lg")
                    train_btn = gr.Button("🚀 Start Training", variant="primary", size="lg")

                custom_config_input = gr.Textbox(
                    label="Override Training Config Path (optional — leave blank to use last generated)",
                    value="",
                    placeholder="/path/to/custom_training_config.toml",
                )

                status_box = gr.Textbox(
                    label="Configuration Status",
                    lines=12,
                    interactive=False,
                    show_copy_button=True,
                )

                log_box = gr.Textbox(
                    label="Training Log",
                    lines=25,
                    interactive=False,
                    show_copy_button=True,
                    autoscroll=True,
                )

            # ================================================================
            # TAB 2 — Advanced Settings
            # ================================================================
            with gr.Tab("Advanced Settings"):
                gr.Markdown(
                    "_These settings are applied when you click **Configure Training**._\n\n"
                    "Defaults match the original notebook."
                )

                with gr.Group():
                    gr.Markdown("### Optimizer & Scheduler")
                    with gr.Row():
                        optimizer_type = gr.Dropdown(
                            label="Optimizer",
                            choices=["AdamW8bit", "AdamW", "Lion", "SGD", "Prodigy"],
                            value=cfg["optimizer_type"],
                        )
                        lr_scheduler = gr.Dropdown(
                            label="LR Scheduler",
                            choices=[
                                "cosine_with_restarts",
                                "cosine",
                                "linear",
                                "constant",
                                "constant_with_warmup",
                                "polynomial",
                            ],
                            value=cfg["lr_scheduler"],
                        )
                    with gr.Row():
                        lr_scheduler_num_cycles = gr.Number(
                            label="LR Scheduler Num Cycles",
                            value=cfg["lr_scheduler_num_cycles"],
                            precision=0,
                            minimum=1,
                        )
                        lr_warmup_steps = gr.Number(
                            label="LR Warmup Steps",
                            value=cfg["lr_warmup_steps"],
                            precision=0,
                            minimum=0,
                        )

                with gr.Group():
                    gr.Markdown("### Batch & Gradient")
                    with gr.Row():
                        train_batch_size = gr.Number(
                            label="Train Batch Size",
                            value=cfg["train_batch_size"],
                            precision=0,
                            minimum=1,
                        )
                        gradient_accumulation_steps = gr.Number(
                            label="Gradient Accumulation Steps",
                            value=cfg["gradient_accumulation_steps"],
                            precision=0,
                            minimum=1,
                        )
                        max_grad_norm = gr.Number(
                            label="Max Grad Norm",
                            value=cfg["max_grad_norm"],
                        )

                with gr.Group():
                    gr.Markdown("### Saving")
                    with gr.Row():
                        save_every_n_epochs = gr.Number(
                            label="Save Every N Epochs",
                            value=cfg["save_every_n_epochs"],
                            precision=0,
                            minimum=1,
                        )
                        save_last_n_epochs = gr.Number(
                            label="Keep Last N Checkpoints",
                            value=cfg["save_last_n_epochs"],
                            precision=0,
                            minimum=1,
                        )

                with gr.Group():
                    gr.Markdown("### Precision & Memory")
                    with gr.Row():
                        mixed_precision = gr.Dropdown(
                            label="Mixed Precision",
                            choices=["bf16", "fp16", "no"],
                            value=cfg["mixed_precision"],
                        )
                        vae_chunk_size = gr.Number(
                            label="VAE Chunk Size",
                            value=cfg["vae_chunk_size"],
                            precision=0,
                            minimum=1,
                        )
                    with gr.Row():
                        gradient_checkpointing = gr.Checkbox(
                            label="Gradient Checkpointing",
                            value=cfg["gradient_checkpointing"],
                        )
                        cache_latents = gr.Checkbox(
                            label="Cache Latents",
                            value=cfg["cache_latents"],
                        )
                        cache_text_encoder_outputs = gr.Checkbox(
                            label="Cache Text Encoder Outputs",
                            value=cfg["cache_text_encoder_outputs"],
                        )
                        vae_disable_cache = gr.Checkbox(
                            label="VAE Disable Cache",
                            value=cfg["vae_disable_cache"],
                        )

                with gr.Group():
                    gr.Markdown("### Noise & Flow")
                    with gr.Row():
                        noise_offset = gr.Number(
                            label="Noise Offset",
                            value=cfg["noise_offset"],
                        )
                        multires_noise_discount = gr.Number(
                            label="Multires Noise Discount",
                            value=cfg["multires_noise_discount"],
                        )
                        timestep_sampling = gr.Dropdown(
                            label="Timestep Sampling",
                            choices=["sigmoid", "uniform", "logit_normal"],
                            value=cfg["timestep_sampling"],
                        )
                        discrete_flow_shift = gr.Number(
                            label="Discrete Flow Shift",
                            value=cfg["discrete_flow_shift"],
                        )

                with gr.Group():
                    gr.Markdown("### Misc")
                    with gr.Row():
                        seed = gr.Number(
                            label="Seed",
                            value=cfg["seed"],
                            precision=0,
                        )
                        num_cpu_threads = gr.Number(
                            label="CPU Threads Per Process",
                            value=cfg["num_cpu_threads_per_process"],
                            precision=0,
                            minimum=1,
                        )

            # ================================================================
            # TAB 3 — Captioning
            # ================================================================
            with gr.Tab("Captioning"):
                gr.Markdown(
                    "Create and improve the `.txt` captions of a dataset. "
                    "**Step 1** writes draft tags with the WD tagger, **step 2** lets the Qwen vision model "
                    "rewrite them using your instruction file. Before a `.txt` is overwritten, the original "
                    "is kept once as `<name>.txt.bak`."
                )

                with gr.Group():
                    gr.Markdown("### Dataset")
                    with gr.Row(elem_classes="dir-row"):
                        caption_directory = gr.Textbox(
                            label="Dataset Folder (same folder you train with)",
                            value=cfg["image_directory"],
                            placeholder="Click 'Browse…' to pick a folder in datasets/",
                            max_lines=1,
                            scale=1,
                        )
                        caption_browse_btn = gr.Button(
                            "📁 Browse…", size="sm", scale=0, min_width=100, elem_classes="browse-btn",
                        )
                    folder_picker(caption_directory, caption_browse_btn, DATASETS_DIR, count_images=True)
                    with gr.Row(equal_height=True, elem_classes="restore-row"):
                        restore_btn = gr.Button(
                            "↩️ Restore original captions (.bak)", size="sm", scale=0, min_width=260,
                        )
                        gr.Markdown(
                            "Copies every `<name>.txt.bak` back to `<name>.txt`, e.g. to run Qwen again from the "
                            "original draft tags. The captions before the restore are kept once as `<name>.txt.prev`."
                        )

                with gr.Group():
                    gr.Markdown("### Step 1 · WD Tagger (draft tags)")
                    with gr.Row():
                        wd_threshold = gr.Slider(
                            label="Tag threshold",
                            minimum=0.2, maximum=0.7, step=0.05, value=0.35,
                            info="Lower = more tags (more mistakes), higher = fewer, safer tags.",
                        )
                        wd_overwrite = gr.Checkbox(
                            label="Overwrite existing .txt files",
                            value=False,
                            info="Off: images that already have a .txt are skipped.",
                        )
                    wd_btn = gr.Button("🏷️ Run WD Tagger", variant="secondary")

                with gr.Group():
                    gr.Markdown("### Step 2 · Qwen refinement")
                    with gr.Row():
                        caption_trigger = gr.Textbox(
                            label="Trigger word",
                            placeholder="mycharname",
                            info="Replaces [@TRIGGER] in the instruction and starts every caption.",
                            max_lines=1,
                        )
                        caption_instruction = gr.Textbox(
                            label="Instruction file",
                            value=str(INSTRUCTION_FILE) if INSTRUCTION_FILE.exists() else "",
                            placeholder="/path/to/instruction.md",
                            max_lines=1,
                        )
                    caption_notes = gr.Textbox(
                        label="Character notes (optional)",
                        lines=4,
                        placeholder=(
                            "Identity (never tag): ...\n"
                            "Always tag when visible: ...\n"
                            "Outfit (tag when visible): ...\n"
                            "Dataset: ..."
                        ),
                        info="Facts about this character and dataset that the model must know. See the help below.",
                    )
                    with gr.Accordion("ℹ️ How to write character notes", open=False):
                        gr.Markdown(CHARACTER_NOTES_HELP)
                    caption_base_url = gr.Textbox(
                        label="Server URL (OpenAI-compatible)",
                        value=os.environ.get(captioning.BASE_URL_ENV, ""),
                        placeholder="http://llama-server:8080/v1",
                        info=(
                            f"The API key is read from the environment variable {captioning.API_KEY_ENV} "
                            + ("(✓ set)." if os.environ.get(captioning.API_KEY_ENV) else "(✗ NOT set).")
                        ),
                        max_lines=1,
                    )
                    caption_taglist = gr.Checkbox(
                        value=True,
                        label="Give Qwen the tagger tag list",
                        info=(
                            "Qwen may only use tags the WD tagger knows (~8,100 general tags) and picks the "
                            "closest one instead of inventing tags. The first image takes about 1-2 minutes longer."
                        ),
                    )
                    refine_btn = gr.Button("✨ Refine captions with Qwen", variant="primary")

                caption_log = gr.Textbox(
                    label="Captioning Log", lines=16, max_lines=16, autoscroll=True, interactive=False,
                )
                with gr.Row():
                    caption_stop_btn = gr.Button("⏹ Stop", variant="stop", size="sm", scale=0, min_width=120)

                wd_event = wd_btn.click(
                    fn=run_wd_tagger_ui,
                    inputs=[caption_directory, wd_overwrite, wd_threshold],
                    outputs=[caption_log],
                )
                refine_event = refine_btn.click(
                    fn=refine_captions_ui,
                    inputs=[caption_directory, caption_trigger, caption_instruction, caption_base_url, caption_notes,
                            caption_taglist],
                    outputs=[caption_log],
                )
                restore_btn.click(fn=restore_captions_ui, inputs=[caption_directory], outputs=[caption_log])
                caption_stop_btn.click(fn=None, cancels=[wd_event, refine_event])

        # ── All advanced inputs collected for passing to configure_training ─
        adv_inputs = [
            optimizer_type, lr_scheduler, lr_scheduler_num_cycles, lr_warmup_steps,
            train_batch_size, gradient_accumulation_steps, max_grad_norm,
            save_every_n_epochs, save_last_n_epochs, mixed_precision,
            gradient_checkpointing, seed, noise_offset, multires_noise_discount,
            timestep_sampling, discrete_flow_shift,
            cache_latents, cache_text_encoder_outputs, vae_chunk_size, vae_disable_cache,
            num_cpu_threads,
        ]

        basic_inputs = [
            project_name, base_model_dropdown, custom_dit_model_path, image_directory, output_directory,
            network_dim, network_alpha, learning_rate, max_train_epochs,
            resolution, repeats, caption_dropout, gpu_dropdown,
        ]

        # ── Configure Training event ─────────────────────────────────────
        configure_btn.click(
            fn=configure_training,
            inputs=basic_inputs + adv_inputs,
            outputs=[status_box, last_train_cfg, last_dataset_cfg],
        )

        # ── Start Training event (generator → streaming) ─────────────────
        train_btn.click(
            fn=start_training,
            inputs=[custom_config_input, gpu_dropdown, num_cpu_threads, base_model_dropdown, custom_dit_model_path],
            outputs=[log_box],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
    )
