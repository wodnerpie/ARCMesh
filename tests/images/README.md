# Image test fixtures

Small committed inputs for `tests/image/image_tests.cpp`. Tests never invoke Python. Regenerate with `python tests/images/generate.py` (Pillow required) and review the binary changes.

| File | Purpose |
|---|---|
| `odd.png` | 7×5 RGBA, exact 8-bit pattern for decode and odd-resolution pyramid tests |
| `alpha.png` | 3×2 RGBA with coverage values 0, 32, 64, 128, 192 and 255 |
| `odd16.png` | 5×3 RGB, 16 bits per channel, non-repeating values |
| `orientation6.tiff` | 4×3 lossless RGB, EXIF orientation 6 |
| `orientation6.png` | 4×3 lossless RGB, PNG `eXIf` orientation 6 |
| `orientation6.jpg` | 8×8 four-colour quadrants, EXIF orientation 6 |
| `profile.png` | 4×2 RGB with an embedded sRGB `iCCP` profile |
| `profile.jpg` | 4×2 RGB with an embedded sRGB APP2 profile |
| `profile.tiff` | 4×2 RGB with an embedded ICC tag |

The profile fixtures verify profile *presence* detection only. T010 assumes sRGB and does not convert ICC profiles; `colorConverted` stays false.
