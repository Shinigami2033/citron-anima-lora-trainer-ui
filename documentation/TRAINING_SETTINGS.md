# Recommended Training Settings

These are the app's default values (`DEFAULTS` in [app.py](../app.py)), pre-filled in the UI on first launch. For most LoRA training these settings will work with ~6 GB VRAM.

If you don't have much training experience, use these defaults as-is. The app's whole focus is being user-friendly, so you shouldn't need to touch most of this.

## What to actually tune

99% of the time, the only settings worth changing are **Network Dim**, **Network Alpha**, and **Repeats**. Everything else can stay at its default.

### Dim & Alpha — depends on base model

- **Anima-Preview3**: `20` for both Dim and Alpha (or `30` if you want more capacity).
- **Anima-base-v1**: `30` for both Dim and Alpha. Anima-base-v1 is less forgiving on small datasets than Preview3.

### Repeats — depends on dataset size (and how much the model resists)

Number of repeats scale with how many images you have. Anima resists some styles more than others, so sometimes you need more repeats than the image count alone would suggest.

Here is my basic formula that I used to get an initial repeat count. 
| Images | Repeats |
|---|---|
| 300+ | 1 |
| 200 | 2 |
| 100 | 4 |
| 50 | 8 |
| 20 | 10 |
| 15 | 15 |
| 1 | 20 |


Real examples from published LoRAs:

| Images | Repeats | Notes |
|---|---|---|
| 1 | ~20 | Possible on Anima-Preview3, but not very flexible. See [chuni pose Anima-3](https://civitai.red/models/2538818/chuni-pose-or-chunibyo-pose-concept-anima) and [virgin islands meme Anima-3](https://civitai.red/models/2536257/virgin-islands-meme-concept-anima). |
| 107 | 3 | [NDY (Artist Style) ANIMAv1](https://civitai.red/models/1995901/) |
| 265 | 3 | [CuteRetroStyle ANIMAv1](https://civitai.red/models/362766/cat-ss-citron-secret-styles-animav1-or-il-or-pony?modelVersionId=2956123) |
| 541 | 1 | [Afrobull (Artist Style) ANIMAv1](https://civitai.red/models/178169/) |
| 794 | 4 | [Disgaea Style - Harada Takehito ANIMAv1](https://civitai.com/models/185413/) |

For styles specifically, larger datasets tend to work better than tiny ones.

You can inspect the training settings used for any published LoRA with [lora-metadata-viewer](https://citronlegacy.github.io/lora-metadata-viewer/).

## Network

| Setting | Default | Notes |
|---|---|---|
| Network Dim | `20` | LoRA rank. Higher = more capacity/detail, larger file, more VRAM. Depends on base model — [see above](#dim--alpha--depends-on-base-model). |
| Network Alpha | `20` | Scaling factor, typically set equal to Network Dim. [See above](#dim--alpha--depends-on-base-model). |
| Learning Rate | `0.0001` | |
| Max Epochs | `10` | |

## Dataset

| Setting | Default | Notes |
|---|---|---|
| Resolution (px) | `768` | |
| Repeats | `10` | Number of times each image is repeated per epoch. Depends on dataset size — [see above](#repeats--depends-on-dataset-size-and-how-much-the-model-resists). |
| Caption Dropout | `0.1` | Fraction of captions randomly dropped during training. |

## Optimizer & Scheduler

| Setting | Default | Notes |
|---|---|---|
| Optimizer | `AdamW8bit` | |
| LR Scheduler | `cosine_with_restarts` | |
| LR Scheduler Num Cycles | `1` | |
| LR Warmup Steps | `100` | |

## Batch & Gradient

| Setting | Default | Notes |
|---|---|---|
| Train Batch Size | `1` | |
| Gradient Accumulation Steps | `1` | |
| Max Grad Norm | `1.0` | |

## Saving

| Setting | Default | Notes |
|---|---|---|
| Save Every N Epochs | `1` | |
| Keep Last N Checkpoints | `4` | |

## Precision & Memory

| Setting | Default | Notes |
|---|---|---|
| Mixed Precision | `bf16` | |
| VAE Chunk Size | `64` | |
| Gradient Checkpointing | `true` | Trades compute for lower VRAM usage. |
| Cache Latents | `true` | |
| Cache Text Encoder Outputs | `true` | |
| VAE Disable Cache | `true` | |

## Noise & Flow

| Setting | Default | Notes |
|---|---|---|
| Noise Offset | `0.03` | |
| Multires Noise Discount | `0.3` | |
| Timestep Sampling | `sigmoid` | |
| Discrete Flow Shift | `1.0` | |

## Misc

| Setting | Default | Notes |
|---|---|---|
| Seed | `42` | |
| CPU Threads Per Process | `1` | |

