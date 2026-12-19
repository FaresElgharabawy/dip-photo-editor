# Photo Editor

A desktop photo editor written in Python with OpenCV and a Tkinter interface. It
implements the filters covered in the Digital Image Processing course (CSE 281)
and adds three larger filters on top of them: document scanning, old-photo
restoration and fruit damage detection.

Everything lives in one file, `editor.py`. The interface is a filter panel on the
left and the image on the right, with a live preview, undo and reset.

## What it does

**Filters from the course**

| Button | Operation |
|---|---|
| Grayscale | colour to grey |
| Negative | intensity inversion |
| Equalize | histogram equalisation on the value channel |
| Median | 3x3 median filter (salt and pepper noise) |
| Blur | 5x5 Gaussian |
| Sharpen | unsharp mask, sigma 3 |
| Edges | Sobel gradient magnitude |
| Cartoon | median plus Gaussian flattening, edges drawn on top |
| Sketch | pencil sketch from a grey divide by an inverted blur |

**Live adjustments** - brightness, contrast, saturation and sharpening sliders
that update the preview while you drag and apply on release.

**Editing** - rotate left and right, flip horizontally and vertically, resize,
undo (also Ctrl+Z), reset.

**Bonus filters** - three filters that go past the curriculum. Each one reports
what it found in the panel under the buttons.

## The three bonus filters

### Document scan

Turns a phone photo of a page into a flat, readable scan.

1. Find the page outline: Canny edges and contours, with a fallback to the
   largest low-saturation bright region when no clean quad is found.
2. Order the corners, grow the quad by 3% to keep a white border, and warp it to
   a straight rectangle with a perspective transform.
3. Flatten the lighting: estimate the background with a morphological close and
   a Gaussian blur of it, then divide the page by that background. This removes
   shadows and uneven light without touching the strokes.
4. Stretch the result to its 2nd and 99th percentiles, then binarise with Otsu.
5. Ink guard: if the black pixels fall outside 0.5%-35% of the page, retry with
   adaptive Gaussian thresholding, and if that also fails return the flattened
   grey page instead. A faint page can never come back blank.
6. Report the Laplacian variance with a sharp or blurry verdict, and the ink
   ratio, so a bad scan is visible immediately.

### Old photo restore

Removes grain, dots and scratches from a scanned print, then lifts the tone.

1. A median pass first, to settle the grain.
2. Speckle mask: a pixel is flagged when it is more than 15 levels brighter or
   darker than the median of its neighbourhood, dilated by 3x3. Dots, grain and
   long scratches are all bright against their local median, so one rule catches
   all three.
3. Inpaint the flagged pixels (Navier-Stokes), then a second median pass.
4. On the L channel: percentile stretch, CLAHE, then an unsharp mask. Colour is
   left alone.
5. Grey-world white balance on the result.

The panel reports how many scratch areas were repaired.

### Fruit damage

Finds damaged patches on a piece of fruit and boxes them.

1. Skin mask: saturated, reasonably bright pixels, closed to fill gaps.
2. Fill the holes that belong to the fruit (specular highlights, stickers) while
   keeping the gaps that are genuinely background.
3. Compare every pixel with the fruit's own colour statistics in LAB - its
   median chroma, colour purity and lightness - instead of a fixed colour range.
   Bruises, mould and rot are what sits far from that median.
4. Clean up with an opening and a close, drop areas under 1.2% of the fruit, and
   draw a box around each remaining patch.
5. Report the damaged percentage and the number of patches.

Because the thresholds are relative to each fruit, it works on green apples as
well as oranges, and it does not box a specular highlight.

## AI editing (Qwen)

An optional panel in the filter column that generates and edits images with
Qwen-Image-2.1-Turbo running locally through stable-diffusion.cpp.

| Button | Operation |
|---|---|
| Text to image | a 1024x1024 image from a text prompt |
| AI edit | the current image changed as the prompt asks, at its own aspect ratio |
| AI multi | one image built from up to 10 reference images and a prompt |

The buttons run `sd-cli` as a subprocess, so this part needs that build plus
four model files. The defaults are:

```
C:\qwen\sd-cli.exe
C:\qwen\models\Qwen-Image-2.1-Turbo-AD-Q4_K.gguf      diffusion model
C:\qwen\models\qwen_image_2.1_vae_bf16.safetensors    VAE
C:\qwen\models\Qwen3VL-8B-Instruct-Q4_K_M.gguf        text encoder
C:\qwen\models\mmproj-Qwen3VL-8B-Instruct-F16.gguf    vision projector
```

The first three cover text to image; the vision projector is read by AI edit and
AI multi. `SD_CLI`, `SD_MODEL`, `SD_VAE`, `SD_LLM` and `SD_VISION` override those
paths.

The panel is optional. Without `sd-cli` and the models the editor starts and
every other filter works as before, and the AI buttons report what is missing.

Qwen-Image-2.1 is released under the Qwen Research License Agreement, which
allows non-commercial use only: research and evaluation. Using these buttons for
anything commercial needs a separate licence from Qwen.

## Running it

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python editor.py
```

`requirements.txt` is OpenCV, NumPy and Pillow. Tkinter ships with Python; on
Linux you may need your distribution's `python3-tk` package.

Open an image with **Open image**, apply filters, and save as PNG or JPG.

## Layout

```
editor.py
├── image helpers          read, write, grey
├── curriculum filters     grayscale, negative, equalize, median, blur, sharpen,
│                          sobel, cartoon, sketch
├── adjustment             brightness, contrast, saturation, sharpening
├── geometry               rotate, flip, resize
├── document scan          page_corners, paper_quad, warp_paper, scan_binarize,
│                          document_enhance, blur_report
├── restore                scratch_mask, scratch_count, old_photo_restore
├── fruit                  fruit_skin, fruit_mask, fruit_damage
├── ai (qwen)              sd_check, sd_command, sd_size, sd_generate,
│                          qwen_text_to_image, qwen_edit, qwen_multi
└── interface              App, ScrollPanel
```

## Notes

- The interface is Tkinter, so it opens a window; there is no command-line mode.
- Document scan works best on a page that fills a good part of the frame and
  contrasts with the surface under it.
- Restore is tuned for scanned prints. On a clean digital photo the speckle mask
  finds very little, which is the correct result.

## Course

CSE 281 - Digital Image Processing.
