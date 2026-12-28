# Photo Editor

A desktop photo editor written in Python with OpenCV and a Qt interface built
with PySide6. It implements the filters covered in the Digital Image Processing
course (CSE 281) and includes tools for document scanning and old-photo
restoration.

The app code is in one file, `editor.py`. The interface has a tool panel on the
left and an image canvas on the right, with a live preview, undo and reset.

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

**Additional image tools** - document scanning and old-photo restoration, with
a report for each.

## Additional image tools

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
2. Speckle mask: by default, a pixel is flagged when it is more than 15 levels
   brighter or darker than the median of its neighbourhood, then dilated by
   3x3. The threshold can be changed in the app. This catches dots, grain and
   scratches that differ from their local median.
3. Inpaint the flagged pixels (Navier-Stokes), then a second median pass.
4. On the L channel: percentile stretch, CLAHE, then an unsharp mask. The colour
   channels are left unchanged during those steps.
5. Optionally apply grey-world white balance to the result; it is enabled by
   default.

The panel reports how many scratch areas were repaired.

## Running it

Python 3.10 or newer for manual setup. The included Windows launcher uses
Python 3.12.

```bash
pip install -r requirements.txt
python editor.py
```

`requirements.txt` installs OpenCV, NumPy, Pillow, and PySide6-Essentials. The
app uses Qt through PySide6; it does not use Tkinter.

On Windows, `run_editor.bat` creates a Python 3.12 environment if needed,
installs the requirements if needed, and launches `editor.py`.

Use **Open** to load an image, apply filters, and save as PNG, JPG, or WebP.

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
└── interface              PhotoEditorWindow, ImageCanvas
```

## Notes

- The interface is Qt/PySide6, so it opens a desktop window; there is no
  command-line mode.
- Document scan works best on a page that fills a good part of the frame and
  contrasts with the surface under it.
- Restore is tuned for scanned prints. On a clean digital photo the speckle mask
  finds very little, which is the correct result.

## Course

CSE 281 - Digital Image Processing.
