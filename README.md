# ComfyUI-Krea2-Steer

## What We Cannot Say

- `certifies_zero_unknowns: false`
- **Sample and checkpoint boundaries:** Reported measurements cover only stock Krea 2 Turbo BF16 (`krea2_turbo_bf16.safetensors`, `qwen3vl_4b_bf16.safetensors`, `qwen_image_vae.safetensors`), 8 steps, `euler`/`simple`, four test prompts, and one seed (`101`), with numerical contrast reported only for two close-up portrait prompts (`woman`, `man`). Behavior across other seeds, prompt distributions, aspect ratios, step counts, schedulers, quantized weights, or Krea 2 finetunes is unverified.
- **Uncommitted raw artifacts and absent CI:** Raw `detail.json` outputs, per-arm PNG renders, text-part sweep sheets, pre-`txtfusion` ablation code/renders, and automated CI test logs are not committed to this repository; only the four composite JPEGs in `docs/` and 8 toy-model unit tests in `tests/test_steer.py` are present.
- **Untested node and tooling paths:** `Krea2SteerFitPictures` is implemented in `nodes.py` but unevaluated. Neither `nodes.py` nor `tools/lab.py` has unit test coverage; multi-node `Krea2SteerApply` chaining (which registers image hooks under the constant `WRAPPER_KEY = "krea2_steer"` in `nodes.py`) and standard ComfyUI LoRA-loader parity for `Krea2SteerExportLoRA` are not verified by repository tests.
- **Shipped files are image-only and attribute-entangled:** Both `directions/krea2-turbo-detail.safetensors` and `directions/krea2-turbo-blur.safetensors` contain only `image` (`[8, 28, 6144]`, F32) and `sigmas` (`[8]`, F32) tensors and no `text` tensor (passing `text_strength != 0` or calling `Krea2SteerExportLoRA` on either raises `ValueError`). The `detail` direction is not pure: it also darkens, adds contrast harshness, and shifts perceived age. The center-crop Laplacian metric in `tools/lab.py` rises with pixel noise as well as genuine texture.
- **Architecture lock-in and example-file conventions:** `nodes.py` requires `txtfusion` and `txtmlp` attributes and hardcodes block indices `0..27`; no non-Krea-2 model has been tested. `examples/plan-detail.json` and `examples/plan-detail-hires.json` define `"smooth"` with inverted sign relative to shipped `krea2-turbo-detail.safetensors`, and `examples/workflow-api.json` fits a new `blur` direction from 8 scenes rather than loading a shipped `.safetensors` via `Krea2SteerLoad`.

## What We Can Falsify

| # | Falsifiable claim | Binary kill condition | Status |
| --- | --- | --- | --- |
| F1 | Both shipped files (`directions/krea2-turbo-detail.safetensors`, `directions/krea2-turbo-blur.safetensors`) store `image` (`F32`, `[8, 28, 6144]`), `sigmas` (`F32`, `[8]`), metadata `format: "krea2-steer-1"`, and no `text` tensor. | Parsing either safetensors header yields mismatched tensor names, dtypes, shapes, or metadata format, or fails `steer.from_tensors(...)`. | *not yet falsified* (headers inspected at commit `d40198a4`) |
| F2 | `steer.py` (importing only stdlib `json` and `torch`) implements cumulative per-block delta injection, linear sigma interpolation, text/reference token exclusion, and safetensors round-trip/merge as specified by the 8 tests in `tests/test_steer.py`. | Running `python -m pytest` with `torch` installed fails any of the 8 tests in `tests/test_steer.py`, or `steer.py` imports a third-party package other than `torch`. | *untested* in repository CI (no workflow or committed test log; reproducible locally on CPU) |
| F3 | On stock Krea 2 Turbo BF16, 8 steps, `euler`/`simple`, seed `101`, `krea2-turbo-detail` monotonically increases center-crop Laplacian std across `-0.5, 0, +0.25, +0.5, +1` at `832x1216` (`woman`: `4.4 -> 11.3`; `man`: `5.0 -> 15.5`) and `0, +0.25, +0.35` at `1664x2432` (`woman`: `5.8 -> 6.9`; `man`: `5.7 -> 8.7`). | Re-running `tools/lab.py` under identical checkpoint, prompts, seed `101`, and settings produces non-monotonic Laplacian std, contradicts the table beyond floating-point/backend variance, or shows noise without texture gain at `+0.15..+0.35`. | *not yet falsified* (author-reported single-seed results; raw `detail.json` not committed) |
| F4 | The `krea2-turbo-detail` direction increases fine detail without darkening, harsher contrast, or perceived aging side effects. | Fixed-seed comparison crops (`docs/detail-crops.jpg`, `docs/detail-whole.jpg`) exhibit darkening, harsher contrast, or older-reading faces alongside added texture. | *falsified* (side effects observed and documented under [Limits](#limits-and-open-questions)) |
| F5 | Directions fitted on stock Krea 2 Turbo BF16 (`768x1024`, 8 steps, `euler`/`simple`) transfer cleanly across unseen prompts, multiple seeds, Krea 2 finetunes/quants, alternative step counts/schedulers, or other DiT models. | Any multi-seed sweep, finetuned checkpoint, alternate scheduler/step count, or ported DiT fails to steer in the intended direction without subject or tone collapse at strength `0.15..0.5`. | *untested* |
| F6 | `Krea2SteerFitPictures` extracts coherent directions from two image batches; chaining multiple `Krea2SteerApply` nodes composes distinct image wrappers without collision; `Krea2SteerExportLoRA` matches `Krea2SteerApply(text_strength=...)` via a standard LoRA loader; raw pre-`txtfusion` injection fails up to `2x` and breaks subjects by `8x`. | Image-batch fitting yields incoherent shifts; chaining two `Krea2SteerApply` nodes drops one wrapper; exported LoRA diverges from `text_strength` on identical seeds; or a controlled pre-`txtfusion` ablation steers cleanly without subject loss. | *untested* (no committed tests, logs, or ablation code for these paths) |

## What We Cannot Falsify

The following commitments are human design, aesthetic, scope, and licensing choices; they carry zero weight inside any formal or empirical verdict above:

- **Aesthetic judgment and strength preferences:** Whether visible pores, grain, darker contrast, bokeh, or smoother skin are preferable, and where subjective "useful" vs "too far" thresholds sit.
- **Project scope and dependency boundary:** Targeting ComfyUI inference-time steering for Krea 2 without training or extra node-runtime dependencies (`dependencies = []` in `pyproject.toml`; `tools/lab.py` optionally uses `numpy`/`Pillow` and tests use `pytest`).
- **Default scene list and format conventions:** Using the 24 English scenes in `steer.DEFAULT_SCENES`, global spatial token averaging, and the `krea2-steer-1` safetensors layout (`text`, `image`, `sigmas`, JSON `krea2_steer` metadata).
- **Licensing and attribution choices:** Releasing code under the MIT License (`LICENSE`), crediting the SDXS-512 CLIP-bias community recipe, and linking the NULSPEC open-questions footer.

---

## Overview

**Steer Krea 2 at inference time. No training, no LoRA, one small file per direction.**

A direction is a slider. Push it one way and rendered pictures shift toward a look; push it the other way and they
shift away. Negative strength works like a negative prompt, which Krea 2 Turbo does not otherwise have at CFG 1.

![Full-size crops: base against the detail direction](docs/detail-crops.jpg)

Same prompt, same seed, Krea 2 Turbo at 1664x2432. The only change is one direction ("detail") at a small
strength. The smooth, airbrushed skin of the base render gets its pores back.

![The same renders, whole picture](docs/detail-whole.jpg)

It is the same person in the same framing. This is not a different prompt or a different seed. Note the side effect:
the steered pictures are darker and a little harsher. That is discussed under [Limits](#limits-and-open-questions).

> **Status: early.** Measured on Krea 2 Turbo (BF16), 8 steps, euler/simple, four test prompts, one seed. Treat the
> numbers as a starting point, not as proof. Issues and counter-examples are welcome.

---

## Use it in five minutes

**1. Install**

```
cd ComfyUI/custom_nodes
git clone https://github.com/Atlas3DSS/ComfyUI-Krea2-Steer
```

No extra Python packages for the ComfyUI nodes (`tools/lab.py` additionally imports `numpy` and `Pillow`; unit tests use `pytest`). Restart ComfyUI. The nodes are under **Krea2/steer**.

**2. Add two nodes to your usual Krea 2 Turbo workflow**

```mermaid
flowchart LR
    U[Load Diffusion Model<br/>Krea 2 Turbo] --> A[Krea2 Steer Apply]
    L[Krea2 Steer Load<br/>krea2-turbo-detail] --> A
    A --> G[your sampler / guider]
```

- **Krea2 Steer Load**: pick `krea2-turbo-detail.safetensors` (it ships with this pack; image part only).
- **Krea2 Steer Apply**: put it between your model loader (after any LoRAs) and the sampler.

**3. Set the strength**

On **Krea2 Steer Apply** set `image_strength` to **0.25** and leave everything else alone. Render. Compare with
`image_strength` 0 on the same seed.

| `image_strength` with `krea2-turbo-detail` | What you get |
| --- | --- |
| -0.5 | smoother than normal |
| 0 | the normal render |
| +0.15 to +0.35 | more fine detail: pores, fabric weave, fur |
| +0.5 | a lot more, darker, the face starts to change |
| +1 | too far: dark and noisy |

![One direction, one slider](docs/strength-sweep.jpg)

That is all you need to use a ready-made direction. `examples/workflow-api.json` is a complete graph in ComfyUI's API
format (fitting and applying a `blur` direction from 8 scenes; drag it into ComfyUI or post it to `/prompt`).

---

## Make your own direction

You describe a look and its opposite in words. The pack measures the difference inside the model.

```mermaid
flowchart LR
    U[Load Diffusion Model] --> F[Krea2 Steer Fit<br/>image, from two wordings]
    C[Load CLIP<br/>type krea2] --> F
    F --> A[Krea2 Steer Apply]
    U --> A
    A --> G[your sampler / guider]
```

1. Add **Krea2 Steer Fit (image, from two wordings)**. Connect your model and CLIP.
2. `toward`: one or two sentences describing the look. Example: `Shallow depth of field, the background blurred into soft bokeh.`
3. `away`: the opposite. Example: `Deep focus, everything sharp from front to back.`
4. Leave `scenes` as it is (24 everyday scenes). Set `steps` to the step count you render with.
5. `save_as`: a name, for example `my-blur`. Run once. It takes a few minutes: the node renders every scene twice.
6. From then on use **Krea2 Steer Load** with your saved file instead of fitting again.

Positive strength moves toward `toward`, negative toward `away`.

![A second direction: blur](docs/blur.jpg)

**Tips for wording**

- Fill in both sides. A contrast is cleaner than one side alone.
- Say only what you mean. A direction carries everything the words imply: "raw photograph" also brightens and adds
  grain, "crisp micro-detail" also darkens. Narrow wording, low strength.
- Start at 0.25 and sweep. Strength 1 means "the whole measured difference" and is usually far too much for the image part.

---

## How it works

A steering direction is a **mean difference**. Run the model on the same everyday scenes under two conditions, average
what the model holds internally in each, subtract. Add that measured shift back in while rendering (one bias vector for
text, or per-block, per-noise-level vectors for the image stream) to steer generations along the same contrast. The idea
comes from a community recipe for SDXS-512 that edits 768 numbers (the final bias of CLIP). Krea 2 is built differently,
so the same logic goes in at different places:

```
prompt -> Qwen3-VL (12 hidden layers) -> txtfusion -> txtmlp -> text tokens (6144 wide)
                                                         ^
                                                         TEXT PART: the bias of txtmlp.3 (one vector)

[text tokens + image tokens] -> block 0 -> block 1 -> ... -> block 27 -> picture
                                  ^          ^                 ^
                                  IMAGE PART: one vector per block and per noise level, added to the image tokens
```

| Part | What is patched | Size | Cost | Character |
| --- | --- | --- | --- | --- |
| Text | bias of `txtmlp.3`, the last layer every text token passes | 6,144 numbers | none (a weight patch) | gentle, keeps the subject; exports as a plain LoRA |
| Image | image tokens leaving each transformer block | 8 noise levels x 28 blocks x 6,144 (5.5 MB) | a few additions per step | strong; global look, detail, focus, tone; can act on some steps or blocks only |

**What did not work**, so nobody repeats it: adding the vector to the raw encoder output (the 12-layer stack, before
`txtfusion`). Up to 2x it does nothing; at 8x the subject is gone.

## All the nodes

| Node | Does |
| --- | --- |
| **Krea2 Steer Load** | Loads a saved direction (your own in `models/krea2_steer/`, or the ones shipped in `directions/`). |
| **Krea2 Steer Apply** | Patches the model. `text_strength`, `image_strength`, a block range and a noise window for the image part. Chain several for several directions (multi-direction chaining is untested in the repository test suite). |
| **Krea2 Steer Fit (image, from two wordings)** | Renders each scene both ways with the same noise and averages how the image tokens differ. Minutes. |
| **Krea2 Steer Fit (text, from two wordings)** | Averages how the text tokens differ between the two wordings. Seconds. |
| **Krea2 Steer Fit (image, from two picture sets)** | The same without words: two batches of pictures, for example real photographs against the model's own renders. Written, not yet evaluated. |
| **Krea2 Steer Export LoRA (text part)** | Writes the text part as a bias-only LoRA any LoRA loader applies, no custom node needed. |

**Apply, in detail**

| Input | Meaning | Start with |
| --- | --- | --- |
| `image_strength` | how far to move inside the image model | -0.25 / +0.25 |
| `text_strength` | how far to move the text the model reads | 2 to 4 |
| `first_block`, `last_block` | which of the 28 blocks the image part acts on | 0 and 27 |
| `start_sigma`, `end_sigma` | the noise window: 1 is the first step, 0 the finished picture. `start_sigma` 0.6 = late steps only, which changes texture and leaves layout alone | 1.0 and 0.0 |

## Measured so far (Krea 2 Turbo)

Fine-detail contrast of a face crop (higher = more pixel-scale texture), `krea2-turbo-detail`, image part:

| Strength | -0.5 | 0 (base) | +0.25 | +0.5 | +1 |
| --- | --- | --- | --- | --- | --- |
| woman, close-up, 832x1216 | 4.4 | 6.5 | 7.4 | 9.0 | 11.3 |
| man, close-up, 832x1216 | 5.0 | 8.1 | 10.0 | 12.7 | 15.5 |

At 1664x2432 (direction fitted at 768x1024): woman 5.8, 6.5, 6.9 and man 5.7, 7.5, 8.7 for base, +0.25, +0.35.
The number rises with noise as well as with real texture, so always look at the crops.

| Setting | Useful range | Past it |
| --- | --- | --- |
| image part, any direction tried | 0.15 to 0.5 | 1 to 2 wrecks the picture |
| image part, late steps only (`start_sigma` 0.6) | up to about 1: texture changes, layout does not | 2 is visible grain |
| text part | -4 to +4 | 8 changes the subject |

## Limits and open questions

- **One model so far.** Fitted and tested on Krea 2 Turbo only. A direction belongs to the weights it was fitted on;
  whether it transfers to finetunes is untested.
- **Directions are not pure.** The detail direction also darkens and adds contrast, and faces read a little older.
  Removing that side effect is the next piece of work.
- **One vector for the whole picture.** The image part shifts every image token alike. It moves global properties; it
  cannot say "only the face".
- **Fit and render alike.** The image part is stored per noise level. Use the step count and scheduler you fitted with.
- **Small sample.** Four prompts and one seed per test.
- **Other models.** The image part only needs transformer blocks that pass a token stream along, as in standard DiT
  image or video architectures. The text part needs that model's own last text layer. Neither has been tried outside
  Krea 2. `AGENTS.md` lists the three places to change.

## Test a direction properly

```
python tools/lab.py examples/plan-detail.json out/detail --server http://127.0.0.1:8188
```

Every arm renders every test prompt with the same seed, so rows differ only by the steering. It writes
`sheet-whole.jpg`, `sheet-crop.jpg` (full-size crops) and `detail.json`. The images on this page were made with it.
`python -m pytest` runs the unit tests (torch only, no GPU).

Agents: read [AGENTS.md](AGENTS.md) for the exact node inputs and the file format.

## Files

| Path | Holds |
| --- | --- |
| `steer.py` | all the maths and model hooks (imports only torch) |
| `nodes.py` | the ComfyUI nodes |
| `directions/` | ready-made directions for stock Krea 2 Turbo (image part only): `detail` (positive = more fine detail, negative = smoother), `blur` (positive = softer background, negative = sharper) |
| `tools/lab.py`, `examples/` | fixed-seed comparison sheets, test plans, one API workflow |
| `tests/` | unit tests |

## Licence

MIT, see [LICENSE](LICENSE). The pictures on this page are renders made for this repository.

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
