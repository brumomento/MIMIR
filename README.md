# MIMIR: Multiple Instance Microscopy Image Registration

[Preprint (arXiv:2612.38098)](https://arxiv.org/abs/2612.38098)

<table>
<tr>
<td width="60%" valign="top">
<p>MIMIR registers whole-slide images of histology sections in the feature space of the pathology foundation model
<a href="https://huggingface.co/MahmoodLab/UNI">UNI</a>. It reconstructs serial-section stacks in 3-D, and it also aligns differently
stained neighbouring sections.</p>
<p>Each slide becomes a set of UNI tokens, four per 114 µm tile. A transformer matches the tokens of two sections, and a decoder
turns the matches into a smooth, bounded B-spline deformation. The model was trained only on synthetic deformations of single
H&amp;E slides, so it needed no registered pairs and no landmarks. For a stack, a closed-form shape prior bounds the distortion
that would otherwise build up in sections far from the anchor.</p>
</td>
<td width="40%" valign="top">
<img src="assets/prostate_orbit.gif" width="100%" alt="3-D reconstruction of a mouse prostate stack, rotating around the stacking axis">
</td>
</tr>
</table>

```
moving + fixed slide
  -> pre-registration   bounded affine (normalised gradient fields), stain-agnostic, a few seconds
  -> UNI tokens         fixed tiles, and the moving slide read through the pre-registration onto the same tiles
  -> MIMIR field        a global pass and overlapping 5 mm windows, blended
  -> symmetric          the same with the roles swapped, the two maps averaged
stack: links chained to an anchor section, with the stack shape prior
```

**Checkpoints.** Omit `--model` to download `mimir_stable` automatically from
[Hugging Face](https://huggingface.co/rkinakhuc3m/mimir). The MIMIR checkpoints are public. UNI requires separate access.
The examples below use a local checkpoint folder containing `config.json` and `model.safetensors`.

## Installation

Use a fresh Python environment (Python 3.9 or later). For GPU inference, install PyTorch and torchvision
builds compatible with your NVIDIA driver before installing MIMIR. With Python 3.12 and an RTX 3090,
we tested the following CUDA 12.1 build.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
python -c "import torch; print(torch.cuda.is_available())"  # expect True for GPU inference
```

Install MIMIR from the repository. For CPU inference, pass `--device cpu` to `mimir register` or `mimir stack`.

```bash
git clone https://github.com/brumomento/MIMIR.git
cd MIMIR
python -m pip install -e .
```

OpenSlide is installed through the `openslide-bin` wheel. MIMIR was tested on one NVIDIA RTX 3090 (24 GB), where a pair of
prostate sections takes about 35 s and a 260-section stack about 90 min, most of it reading tiles and extracting features.

**UNI access.** UNI is gated: request access on its [Hugging Face page](https://huggingface.co/MahmoodLab/UNI), accept its
terms, and log in once with `hf auth login`. MIMIR downloads UNI on first use. If you
already have UNI's `pytorch_model.bin`, pass its path with `--uni` (command line) or `uni=` (Python).

## Quick start

Register a pair (moving onto fixed):

```bash
mimir register fixed.svs moving.svs --model ./checkpoints/mimir_stable --out pair/
```

This writes `pair/transform.npz` (moving → fixed), `pair/prereg.json` (the affine pre-registration) and three previews at
8 µm/px: `fixed.png`, `moving_registered.png` and `overlay.png` (fixed in magenta, moving in green, aligned tissue dark).

Map points from the moving slide into the fixed one (CSV with `x,y` in level-0 pixels):

```bash
mimir apply pair/transform.npz points.csv --header              # --inverse for fixed -> moving
```

Reconstruct a stack (slides given in section order):

```bash
mimir stack sec_*.svs --model ./checkpoints/mimir_stable --out stack/ --section-um 5
```

This writes one transform per link in `stack/links/`, the reconstruction in `stack/stack.npz` and the aligned volume in
`stack/volume.tif` at 8 µm/px (`--volume-um`). The anchor is the middle section (`--anchor`), and the stack prior is on
(`--no-prior` gives the plain chain of links).

Pixel sizes are read from the slides' metadata. For images without it, such as PNG or JPEG, pass `--um-per-px`. All slides
of a pair or stack must share one pixel size.

## Python

```python
from mimir import Image, MIMIR, preregister, reconstruct

fixed, moving = Image("fixed.svs"), Image("moving.svs")        # or Image(path, um_per_px=0.5)
A = preregister(fixed, moving)["A"]                           # 2x3 affine, moving -> fixed, level-0 px
reg = MIMIR(model="./checkpoints/mimir_stable")
T, info = reg.register(fixed, moving, A)
xy_fixed = T(xy_moving)                                       # level-0 px; T.inverse(xy_fixed) goes back
T.save("transform.npz")

# a stack: link k maps section k+1 onto section k
images = [Image(p) for p in paths]
As = [preregister(images[k], images[k + 1])["A"] for k in range(len(images) - 1)]
links = reg.register_stack(images, As)
stack = reconstruct(images, links)                            # anchor in the middle, stack prior on
volume = stack.volume(um_per_px=8)                            # [N, h, w, 3] uint8
xy_in_volume = stack.from_section(k, xy_in_section_k)         # and stack.to_section(k, xy_in_volume)
```

`MIMIR(model="./checkpoints/mimir_stable", cache="tokens/")` stores the UNI tokens of every tile. Later runs on the same slides, with any checkpoint, then skip
feature extraction, which takes most of the run time.

## Checkpoints

Pass a local checkpoint folder to `--model` or `MIMIR(model=...)`. The loader looks up checkpoint names in [rkinakhuc3m/mimir](https://huggingface.co/rkinakhuc3m/mimir) by default. Set `MIMIR_HF_REPO` to use another repository with the same folder structure.

| Name | Use |
|---|---|
| `mimir_stable` | The model of the paper. Default, for serial sections and general use. |
| `mimir_stable_crossstain` | `mimir_stable` fine-tuned on public cross-stain sections (HyReCo). For pairs of different stains. |
| `ablation/...` | The models of the paper's ablation study (Table VI), including the seeds that stalled in training. For reproducing the paper. |

## Inputs, outputs and conventions

- Coordinates are level-0 pixels `(x, y)` of each slide.
- A pair transform maps moving → fixed. In a stack, link `k` maps section `k+1` → section `k`.
- `transform.npz` holds plain arrays: the affine `A` and, per direction, the field on a 256 × 256 grid with its centre and
  half-width.
- `stack.npz` holds, for every section, its map from the anchor frame (a 20 µm grid over the anchor section plus a 1 mm
  margin) into the section's level-0 pixels.
- Slides can be pyramidal TIFF, SVS or OME-TIFF, any other format OpenSlide reads, or flat PNG, JPEG and TIFF images.

## Limitations

- MIMIR refines its affine pre-registration, and its displacements are bounded (about 0.38 mm within a 5 mm window). Pairs
  that the pre-registration leaves grossly misaligned, such as torn or folded sections, are not recovered.
- `mimir_stable` was trained on H&E. Use `mimir_stable_crossstain` for other stains.
- The stack prior bounds accumulated shape change at the cost of some drift. It does not correct a smooth drift of the whole
  stack.
- UNI sees every tile at about 0.5 µm/px. Images scanned at a coarser pixel size are upsampled for it, which can lower
  accuracy.

## Reproducing the paper

`reproduce/` holds the evaluation scripts for the public test sets (Kartasalo stacks, ANHIR, CRC1) and the scripts that write
the paper's tables. See the [reproduction guide](reproduce/README.md).

## Licence and citation

Copyright (c) 2026 MIMIR contributors.

The MIMIR code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).
The code licence does not cover the separately distributed model weights or grant rights to UNI.

- **Weights:** CC BY-NC 4.0, for non-commercial academic research only. They were trained on the outputs of UNI, whose
  [terms](https://huggingface.co/MahmoodLab/UNI) prohibit commercial use of models trained on its outputs. Using MIMIR also
  requires accepting UNI's terms.
- **Data credits:** the cross-stain fine-tune used HyReCo (Lotz et al., J. Med. Imaging 2023, CC BY-SA 4.0).

If you use MIMIR, please cite our preprint and UNI (Chen et al., Nature Medicine 2024).

```bibtex
@misc{kinakh2026mimir,
  title   = {{MIMIR}: Self-Supervised Whole-Slide Image Registration in Foundation-Model Feature Space},
  author  = {Kinakh, Roman and Felipe, Irene and Real, Francisco X. and Lachowski, Dariusz and Mu{\~n}oz-Barrutia, Arrate},
  year    = {2026},
  eprint  = {2612.38098},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi     = {10.48550/arXiv.2612.38098},
  url     = {https://arxiv.org/abs/2612.38098}
}
```
