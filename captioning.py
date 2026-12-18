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
import csv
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

# Valid Danbooru style/medium tags that the WD tagger vocabulary does not contain.
EXTRA_KNOWN_TAGS = {"3d", "anime screencap", "pixel art", "game cg", "official art"}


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


# ---------------------------------------------------------------------------
# Caption post-processing: trigger first, duplicates removed, unknown tags flagged
# ---------------------------------------------------------------------------

def tagger_vocabulary_file(model_dir: Path) -> Path:
    return Path(model_dir) / WD_TAGGER_REPO.replace("/", "_") / "selected_tags.csv"


def load_known_tags(model_dir: Path) -> set[str] | None:
    """All tag names the WD tagger knows (underscores replaced by spaces), or None if not downloaded."""
    csv_file = tagger_vocabulary_file(model_dir)
    if not csv_file.is_file():
        return None
    with open(csv_file, newline="", encoding="utf-8") as f:
        known = {row["name"].replace("_", " ").strip().lower() for row in csv.DictReader(f) if row.get("name")}
    return known | EXTRA_KNOWN_TAGS


def load_tag_list(model_dir: Path) -> list[str] | None:
    """General tags of the WD tagger (no character or rating tags), most common first, or None."""
    csv_file = tagger_vocabulary_file(model_dir)
    if not csv_file.is_file():
        return None
    with open(csv_file, newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row.get("category") == "0" and row.get("name")]
    rows.sort(key=lambda row: -int(row.get("count") or 0))
    return [row["name"].replace("_", " ").strip().lower() for row in rows]


TAG_LIST_RULE = """

ALLOWED TAGS
Every tag you write (except the trigger word) MUST be copied exactly from this list.
If what you see has no exact tag here, use the closest tag from the list (e.g.
"cherry blossoms" instead of "cherry blossom tree", "v" instead of "v pose"), or
leave it out. Never invent a tag that is not in this list.
"""

# Count tags that mean somebody besides the character is in the image.
OTHER_PERSON_TAGS = {
    "1other", "2others", "3others", "4others", "5others", "6+others", "multiple others",
    "1boy", "2boys", "3boys", "4boys", "5boys", "6+boys", "multiple boys",
    "2girls", "3girls", "4girls", "5girls", "6+girls", "multiple girls",
}


def _normalize_tag(tag: str) -> str:
    return re.sub(r"\s+", " ", tag.replace("_", " ")).strip().lower()


def clean_caption(caption: str, trigger: str) -> tuple[str, list[str]]:
    """Put the trigger first, normalize tags and drop duplicates. Returns (caption, removed duplicates)."""
    trigger_key = _normalize_tag(trigger)
    seen, tags, duplicates = set(), [], []
    for raw in caption.split(","):
        tag = _normalize_tag(raw)
        if not tag or tag == trigger_key:
            continue
        if tag in seen:
            duplicates.append(tag)
            continue
        seen.add(tag)
        tags.append(tag)
    # "solo" means nobody else is in the image, "solo focus" means someone else is: keep the specific one.
    if "solo focus" in seen and "solo" in seen:
        tags.remove("solo")
        duplicates.append("solo (contradicts solo focus)")
    elif "solo" in seen and seen & OTHER_PERSON_TAGS:
        # "solo" plus another person is a contradiction: she is the focus, but not alone.
        tags[tags.index("solo")] = "solo focus"
        duplicates.append("solo → solo focus (another person is tagged)")
    return ", ".join([trigger] + tags), duplicates


def restore_backups(folder) -> Iterator[str]:
    """Copy every <name>.txt.bak back to <name>.txt. The current .txt is kept once as <name>.txt.prev."""
    folder = _check_folder(folder)
    backups = sorted(folder.glob("*.txt.bak"), key=lambda p: p.name.lower())
    yield f"Folder: {folder}"
    if not backups:
        yield "No .txt.bak files found - nothing to restore."
        return
    for bak in backups:
        txt = bak.with_name(bak.name[: -len(".bak")])
        if txt.exists():
            shutil.copy2(txt, txt.with_name(txt.name + ".prev"))
        shutil.copy2(bak, txt)
    yield f"✓ Restored {len(backups)} caption(s) from .txt.bak (the .bak files are kept)."
    yield "ℹ️ The captions before this restore are saved once as <name>.txt.prev."


def refine_captions(
    folder, instruction_path, trigger: str, base_url: str,
    character_notes: str = "", known_tags: set[str] | None = None,
    tag_list: list[str] | None = None,
) -> Iterator[str]:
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
    if tag_list:
        # Kept at the end of the system prompt, which is the same for every image: the server
        # reads the long list once and reuses it (prompt cache) for the following images.
        allowed = list(dict.fromkeys(tag_list + sorted(EXTRA_KNOWN_TAGS)))
        system_prompt += TAG_LIST_RULE + ", ".join(allowed) + "\n"
    character_notes = (character_notes or "").strip()
    images = list_images(folder)
    pairs = [img for img in images if caption_file(img).exists()]
    without_txt = [img.name for img in images if not caption_file(img).exists()]

    yield f"Folder: {folder}"
    yield f"{len(pairs)} image(s) with .txt to refine, {len(without_txt)} without .txt (skipped)."
    yield "Character notes: " + ("used" if character_notes else "none")
    if tag_list:
        yield (f"Tag list: {len(tag_list)} tagger tags given to the model "
               "(the first image takes longer, about 1-2 minutes, the others are fast).")
    if known_tags is None:
        yield "ℹ️ Tag check skipped: tagger vocabulary not found (run the WD tagger once to download it)."

    done, failed, unknown_count = 0, [], {}
    for i, img in enumerate(pairs, 1):
        txt = caption_file(img)
        draft = txt.read_text(encoding="utf-8", errors="replace").strip()
        request = f"File name: {txt.name}\n"
        if character_notes:
            request += f"CHARACTER NOTES (from the user, they take priority):\n{character_notes}\n\n"
        request += f"Draft tags (WD tagger or an earlier caption, may contain mistakes):\n{draft}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": request},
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
        caption, duplicates = clean_caption(caption, trigger)
        backup_caption(txt)
        txt.write_text(caption + "\n", encoding="utf-8")
        done += 1
        yield f"[{i}/{len(pairs)}] ✓ {txt.name}: {caption}"
        if duplicates:
            yield f"      ↳ cleaned up: {', '.join(duplicates)}"
        if known_tags is not None:
            unknown = [t for t in caption.split(", ")[1:] if t not in known_tags]
            if unknown:
                yield f"      ↳ ⚠️ not in tagger vocabulary (check): {', '.join(unknown)}"
                for t in unknown:
                    unknown_count[t] = unknown_count.get(t, 0) + 1

    yield f"✓ Finished: {done} caption(s) updated, {len(failed)} failed."
    if failed:
        yield f"⚠️ Failed: {', '.join(failed)}"
    if without_txt:
        yield f"ℹ️ Without .txt (run the WD tagger first): {', '.join(without_txt)}"
    if unknown_count:
        ranked = sorted(unknown_count.items(), key=lambda kv: (-kv[1], kv[0]))
        yield ("⚠️ Tags not in the tagger vocabulary (may be invented or just rare), count: "
               + ", ".join(f"{t} ({n})" for t, n in ranked))
