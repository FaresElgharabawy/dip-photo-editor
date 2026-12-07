# DIP Photo Editor

A small photo editor in one Python file (OpenCV + Tkinter). Built for the Digital Image Processing course (CSE 281).

## Features
- Sliders with live preview: brightness, contrast, saturation, sharpen
- Filters: grayscale, negative, histogram equalization, median, Gaussian blur, unsharp sharpen, Sobel edges, cartoon, pencil sketch
- Edits: rotate, flip, resize, undo, reset, save PNG/JPG

## Run
```
python -m pip install -r requirements.txt
python editor.py
```

## Course techniques
Grayscale (L3), negative (L4), histogram equalization (L5), median and Gaussian filters (L6), Sobel edges (L7), unsharp masking (L8). Saturation is beyond the lectures.

## Screenshots
![Sketch](screenshots/sketch.png)
![Sliders](screenshots/sliders.png)
