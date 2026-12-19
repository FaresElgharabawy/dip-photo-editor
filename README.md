# Photo Editor

A desktop photo editor written in Python with OpenCV and a Tkinter interface. It
implements the filters covered in the Digital Image Processing course (CSE 281).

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
├── ai (qwen)              sd_check, sd_command, sd_size, sd_generate,
│                          qwen_text_to_image, qwen_edit, qwen_multi
└── interface              App, ScrollPanel
```

## Notes

- The interface is Tkinter, so it opens a window; there is no command-line mode.

## Course

CSE 281 - Digital Image Processing.
