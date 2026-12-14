# RGBTransform

Preprocessing and false-colour (RGB) rendering of multispectral pollen images
recorded with an ImageStream®X Mk II imaging flow cytometer (Amnis/Cytek), using the
two-camera, 12-channel set-up and band-pass filters described by Dunker et al. (2021).

The package does two things:

1. **Preprocessing** of exported multi-channel TIFFs (`PreprocessingPipeline`):
   removal of saturated pixel values, scaling of 12-bit / 16-bit data to `[0, 1]`,
   per-channel background subtraction and masking of the particle with the
   instrument's segmentation mask.
2. **RGB rendering**: every fluorescence channel is treated as a band of the
   visible spectrum (filter ranges below) and integrated with the CIE 1931 colour
   matching functions into an RGB image in a chosen colour space (UHD/BT.2020,
   HDTV/BT.709, sRGB, SMPTE).

It is implemented in PyTorch (falls back to NumPy when PyTorch is not installed) so it
can be used directly as a `torchvision`-style transform in a data loading pipeline.

## Channel layout and filters

Channel indices are 0-based positions in the 12-channel image (instrument channel in
parentheses). Filter ranges follow the instrument configuration of Dunker et al. (2021).

| Camera | Index (Ch) | Content | Band used for rendering (nm) |
|---|---|---|---|
| 1 | 0 (Ch1) | brightfield | – |
| 1 | 1 (Ch2) | fluorescence | 495–560 |
| 1 | 2 (Ch3) | fluorescence | 560–594 |
| 1 | 3 (Ch4) | fluorescence | 595–625 |
| 1 | 4 (Ch5) | fluorescence | 660–745 |
| 1 | 5 (Ch6) | side scatter | – |
| 2 | 6 (Ch7) | fluorescence | 435–480 |
| 2 | 7 (Ch8) | fluorescence | 505–570 |
| 2 | 8 (Ch9) | brightfield | – |
| 2 | 9 (Ch10) | fluorescence | 595–625 |
| 2 | 10 (Ch11) | fluorescence | 660–745 |
| 2 | 11 (Ch12) | fluorescence | 745–780 |

Bands, brightfield indices, colour space and the colour matching table live in
[`rgb_transform/config.toml`](rgb_transform/config.toml). A different file can be
passed with `config_file=...`.

### Accepted inputs

`PreprocessingPipeline` expects a tensor shaped `[C, H, W]` with

- **24 channels**: 12 image channels followed by 12 mask channels. The background
  is estimated per channel from pixels outside the mask and subtracted; with
  `apply_mask=True` everything outside the mask is set to zero.
- **18 channels**: 9 + 9 layout, padded internally to 24.
- **12 or 8 channels**: image channels only (no background subtraction or masking).

Pixel values `>= 65000` are treated as defective and set to 0. Images whose maximum
is above 4095 are scaled as 16-bit, otherwise as 12-bit data.

## Installation

```bash
pip install "git+https://github.com/CeadeS/RGBTransform@v0.1.0"          # core
pip install "rgb-tranform[torch] @ git+https://github.com/CeadeS/RGBTransform@v0.1.0"   # with PyTorch
```

The distribution is named `rgb-tranform`; the import name is `rgb_transform`.

## Usage

```python
import torch
from tifffile import imread
from rgb_transform import PreprocessingPipeline, cs_uhd

im = torch.as_tensor(imread("particle.tif").astype("int32")).movedim(-1, 0)  # [24, H, W]

# masked, background-corrected original channels as uint8, shape [12, H, W]
pre = PreprocessingPipeline(cs=cs_uhd, apply_mask=True, return_original_channels=True)
channels = pre(im)

# one RGB image per camera, each shape [3, H, W]
to_rgb = PreprocessingPipeline(cs=cs_uhd, cams=2)
rgb_cam1, rgb_cam2 = to_rgb(im)
```

Used as a transform:

```python
from torchvision import transforms
t = transforms.Compose([
    PreprocessingPipeline(cs=cs_uhd, apply_mask=True, return_original_channels=True),
    transforms.ConvertImageDtype(torch.float),
])
```

## Tools

`tools/` contains two stand-alone helpers:

- `to_one_file.py` (needs the `gui` extras for `tqdm`): stacks single-channel TIFF exports (`<name>_Ch1.tif`, `<name>_Ch2.tif`, …)
  into one multi-channel TIFF per particle, channel-first (`C × H × W`); `-t` writes
  `W × H × C` instead.
  ```bash
  python tools/to_one_file.py <input_dir> -o <output_dir> [-r] [-n]
  ```
- `rgb_transformer.py`: a small PyQt5 viewer that renders a folder of multi-channel
  TIFFs as RGB. Install the GUI extras (`pip install "rgb-tranform[gui,torch] @ git+https://github.com/CeadeS/RGBTransform@v0.1.0"`)
  and run it from the `tools/` directory so it finds `config_gui.toml`:
  ```bash
  cd tools && python rgb_transformer.py
  ```

## Reference

The instrument set-up, channel configuration and filters are those of:

> Dunker, S., Motivans, E., Rakosy, D., Boho, D., Mäder, P., Hornick, T. & Knight, T. M. (2021).
> Pollen analysis using multispectral imaging flow cytometry and deep learning.
> *New Phytologist*, 229(1), 593–606. https://doi.org/10.1111/nph.16882

## Acknowledgements

The spectrum-to-colour conversion (`ColourSystem`, `xyz_from_xy`, the colour-space
definitions) is adapted from Christian Hill's
[`colour_system.py`](https://scipython.com/documents/72/colour_system.py)
(scipython.com, "Converting a spectrum to a colour"). The colour matching table is the
CIE 1931 2° standard observer.

## License

ISC, see [LICENSE](LICENSE).
