"""
Dataset captioning helpers.

1. WD14 tagger (draft tags): wraps sd-scripts/finetune/tag_images_by_wd14_tagger.py and
   writes one .txt per image with the same base name.
2. Qwen refinement: sends every image + its .txt to an OpenAI-compatible vision model
   (e.g. llama.cpp server) together with a captioning instruction and writes the result back.

Before a .txt file is overwritten, the original is kept once as "<name>.txt.bak".
The API key is never stored: it is read from the LLAMA_API_KEY environment variable.
"""

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}

WD_TAGGER_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"

API_KEY_ENV = "LLAMA_API_KEY"
BASE_URL_ENV = "LLAMA_BASE_URL"

TRIGGER_PLACEHOLDERS = ("\\[@TRIGGER]", "[@TRIGGER]")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def list_images(folder: Path) -> list[Path]:
    """Images directly inside folder (no subfolders), sorted by name."""
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: p.name.lower(),
    )


def caption_file(image: Path) -> Path:
    return image.with_suffix(".txt")


def backup_caption(txt: Path) -> None:
    """Keep the first original of a caption as <name>.txt.bak (never overwritten)."""
    bak = txt.with_name(txt.name + ".bak")
    if txt.exists() and not bak.exists():
        shutil.copy2(txt, bak)


def _check_folder(folder) -> Path:
    path = Path(str(folder or "").strip().strip('"').strip("'"))
    if not str(path) or str(path) == ".":
        raise ValueError("Please select a dataset folder first.")
    if not path.is_dir():
        raise ValueError(f"Folder not found: {path}")
    return path


# ---------------------------------------------------------------------------
# 1. WD14 tagger
# ---------------------------------------------------------------------------

def run_wd_tagger(
    folder,
    sd_scripts_dir: Path,
    model_dir: Path,
    overwrite: bool = False,
    general_threshold: float = 0.35,
    character_threshold: float = 0.85,
) -> Iterator[str]:
    """Tag all images in folder. Yields log lines."""
    folder = _check_folder(folder)
    images = list_images(folder)
    todo = images if overwrite else [img for img in images if not caption_file(img).exists()]
    skipped = len(images) - len(todo)

    yield f"Folder: {folder}"
    yield f"{len(images)} image(s) found, {len(todo)} to tag, {skipped} skipped (already have a .txt)."
    if not todo:
        yield "Nothing to do."
        return

    script = Path(sd_scripts_dir) / "finetune" / "tag_images_by_wd14_tagger.py"
    if not script.exists():
        raise FileNotFoundError(f"Tagger script not found: {script}")

    # The tagger always processes a whole folder and writes the .txt next to each image.
    # To tag only the selected images, link them into a temporary staging folder.
    with tempfile.TemporaryDirectory(prefix="wd_tagger_") as tmp:
        stage = Path(tmp)
        for img in todo:
            os.symlink(img.resolve(), stage / img.name)

        cmd = [
            sys.executable, str(script.relative_to(sd_scripts_dir)), str(stage),
            "--onnx",
            "--repo_id", WD_TAGGER_REPO,
            "--model_dir", str(Path(model_dir).resolve()),
            "--caption_extension", ".txt",
            "--remove_underscore",
            "--general_threshold", f"{general_threshold:.2f}",
            "--character_threshold", f"{character_threshold:.2f}",
        ]
        yield "Starting WD tagger (the model is downloaded once on first use, ~1.2 GB) ..."
        proc = subprocess.Popen(
            cmd, cwd=str(sd_scripts_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1", "COLUMNS": "200"},
        )
        try:
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    yield line
            rc = proc.wait()
        finally:
            if proc.poll() is None:  # cancelled from the UI
                proc.kill()
                proc.wait()

        if rc != 0:
            yield f"❌ WD tagger failed (exit code {rc}). See the log above."
            return

        written, missing = 0, []
        for img in todo:
            produced = stage / (img.stem + ".txt")
            if not produced.exists():
                missing.append(img.name)
                continue
            target = caption_file(img)
            backup_caption(target)
            shutil.copyfile(produced, target)
            written += 1

    yield f"✓ WD tagger finished: {written} caption file(s) written."
    if missing:
        yield f"⚠️ No tags produced for: {', '.join(missing)}"


# ---------------------------------------------------------------------------
# 2. Qwen refinement (OpenAI-compatible chat completions with image input)
# ---------------------------------------------------------------------------

def load_instruction(path, trigger: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    for placeholder in TRIGGER_PLACEHOLDERS:
        text = text.replace(placeholder, trigger)
    return text


def encode_image(path: Path, max_side: int = 1024) -> str:
    """Return the image as a base64 JPEG data URL, downscaled to max_side."""
    with Image.open(path) as im:
        im.seek(0)  # first frame of GIFs
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            background = Image.new("RGB", im.size, (255, 255, 255))
            background.paste(im, mask=im.split()[-1])
            im = background
        else:
            im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_caption(reply: str) -> str | None:
    """Extract the single caption line from a reply in the 'FILE: x.txt + code block' format."""
    if not reply:
        return None
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    block = re.search(r"```[^\n`]*\n?(.*?)```", reply, flags=re.S)
    if block:
        candidate = block.group(1)
    else:
        candidate = re.sub(r"^\s*FILE:.*$", "", reply, flags=re.M)
    lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    if not lines:
        return None
    caption = re.sub(r"\s+", " ", lines[0]).strip().strip(",").strip()
    return caption or None


def chat_completion(base_url: str, api_key: str, messages: list, timeout: int = 600) -> str:
    body = {
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1024,
        # Qwen chat templates: skip the "thinking" part, the instruction asks for a plain answer.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Server answered HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Server not reachable: {e.reason}") from None
    return result["choices"][0]["message"].get("content") or ""


def refine_captions(folder, instruction_path, trigger: str, base_url: str) -> Iterator[str]:
    """Let the vision model rewrite every image's .txt. Yields log lines."""
    folder = _check_folder(folder)
    trigger = (trigger or "").strip()
    if not trigger:
        raise ValueError("Please enter a trigger word.")
    base_url = (base_url or "").strip()
    if not base_url:
        raise ValueError(f"Please enter the server URL (or set {BASE_URL_ENV}).")
    api_key = os.environ.get(API_KEY_ENV, "")
    if not api_key:
        raise ValueError(f"Environment variable {API_KEY_ENV} is not set.")
    instruction_path = Path(str(instruction_path or "").strip())
    if not instruction_path.is_file():
        raise ValueError(f"Instruction file not found: {instruction_path}")

    system_prompt = load_instruction(instruction_path, trigger)
    images = list_images(folder)
    pairs = [img for img in images if caption_file(img).exists()]
    without_txt = [img.name for img in images if not caption_file(img).exists()]

    yield f"Folder: {folder}"
    yield f"{len(pairs)} image(s) with .txt to refine, {len(without_txt)} without .txt (skipped)."

    done, failed = 0, []
    for i, img in enumerate(pairs, 1):
        txt = caption_file(img)
        draft = txt.read_text(encoding="utf-8", errors="replace").strip()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": f"File name: {txt.name}\nWD tagger draft tags:\n{draft}"},
                {"type": "image_url", "image_url": {"url": encode_image(img)}},
            ]},
        ]
        try:
            caption = parse_caption(chat_completion(base_url, api_key, messages))
        except Exception as e:  # keep going with the next image
            failed.append(img.name)
            yield f"[{i}/{len(pairs)}] ❌ {img.name}: {e}"
            continue
        if not caption:
            failed.append(img.name)
            yield f"[{i}/{len(pairs)}] ❌ {img.name}: no caption found in the answer, file left unchanged."
            continue
        if not caption.lower().startswith(trigger.lower()):
            caption = f"{trigger}, {caption}"
        backup_caption(txt)
        txt.write_text(caption + "\n", encoding="utf-8")
        done += 1
        yield f"[{i}/{len(pairs)}] ✓ {txt.name}: {caption}"

    yield f"✓ Finished: {done} caption(s) updated, {len(failed)} failed."
    if failed:
        yield f"⚠️ Failed: {', '.join(failed)}"
    if without_txt:
        yield f"ℹ️ Without .txt (run the WD tagger first): {', '.join(without_txt)}"
