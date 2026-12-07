"""
Simple photo editor - one file, one window.
OpenCV does the image processing, Tkinter draws the window.

Run:   python editor.py
Need:  pip install opencv-python numpy pillow
"""

import os

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, simpledialog
from PIL import Image, ImageTk

# the colours of the window
BG = "#1b1c20"       # window background
PANEL = "#22242a"    # side panel
BUTTON = "#33363f"   # buttons and slider grooves
TEXT = "#e6e6e6"     # normal text
GREY = "#8b93a1"     # small grey text


# ==========================================================
#  Image processing (no window here, just OpenCV and NumPy)
# ==========================================================

def to_gray(img):
    """Colour image -> one channel grayscale."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def read_image(path):
    """Read an image file (works with Arabic file names too)."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, img):
    """Save an image file (same reason as read_image)."""
    ok, buffer = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buffer.tofile(path)


def grayscale(img):
    """Grayscale, kept as 3 channels so every filter returns the same shape."""
    return cv2.cvtColor(to_gray(img), cv2.COLOR_GRAY2BGR)


def negative(img):
    """Negative image: 255 - pixel."""
    return 255 - img


def equalize(img):
    """Histogram equalization on the brightness (V of HSV), so the colours stay."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return cv2.cvtColor(cv2.merge([h, s, cv2.equalizeHist(v)]), cv2.COLOR_HSV2BGR)


def median(img):
    """Median filter 3x3: removes salt and pepper noise."""
    return cv2.medianBlur(img, 3)


def gaussian_blur(img):
    """Gaussian blur 5x5."""
    return cv2.GaussianBlur(img, (5, 5), 0)


def sharpen(img):
    """Unsharp masking: image + (image - blurred image)."""
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.5, blurred, -0.5, 0)


def sobel(img):
    """Sobel edges: the length of the gradient in x and y."""
    gray = to_gray(img)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    edges = np.clip(magnitude, 0, 255).astype(np.uint8)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def cartoon(img):
    """Cartoon: flat colours (median + big blur) with the strong edges on top."""
    flat = cv2.GaussianBlur(cv2.medianBlur(img, 7), (15, 15), 0)
    edges = to_gray(sobel(flat))               # edges of the flat image: no texture
    limit = max(40, int(edges.max() * 0.25))   # keep the top 25% of the edges
    out = flat.copy()
    out[edges > limit] = (20, 20, 20)
    return out


def sketch(img):
    """Pencil sketch: gray, inverted blur, then divide (colour dodge)."""
    gray = to_gray(img)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    pencil = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(pencil, cv2.COLOR_GRAY2BGR)


def adjust(img, brightness, contrast, saturation, sharp_amount):
    """The sliders: brightness, contrast, saturation, sharpen."""
    out = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    if saturation != 1.0:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if sharp_amount > 0:
        blurred = cv2.GaussianBlur(out, (0, 0), 3)
        out = cv2.addWeighted(out, 1 + sharp_amount, blurred, -sharp_amount, 0)

    return out


def rotate_cw(img):
    """Rotate 90 degrees clockwise."""
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def rotate_ccw(img):
    """Rotate 90 degrees counter clockwise."""
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def flip_h(img):
    """Mirror left to right."""
    return cv2.flip(img, 1)


def flip_v(img):
    """Mirror top to bottom."""
    return cv2.flip(img, 0)


# ==========================================================
#  The window
# ==========================================================

def grid_buttons(parent, items, columns=2):
    """Put (text, command) pairs in a grid of buttons."""
    box = tk.Frame(parent, bg=PANEL)
    box.pack(fill="x")
    for index, (text, command) in enumerate(items):
        button = tk.Button(box, text=text, width=11, bg=BUTTON, fg=TEXT,
                           activebackground="#4a90d9", activeforeground="white",
                           relief="flat", command=command)
        button.grid(row=index // columns, column=index % columns, padx=2, pady=2)


def section(parent, text):
    """A small grey title above a group of controls."""
    tk.Label(parent, text=text, bg=PANEL, fg=GREY,
             font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(10, 2))


class App:

    def __init__(self, root):
        self.root = root
        self.original = None    # the image as it was opened
        self.image = None       # the current image (filters applied)
        self.shown = None       # the image on the screen right now
        self.history = []       # older versions, for Undo
        self.name = "no image"
        self.tk_image = None    # Tkinter forgets the image if we do not keep it
        self.box = (0, 0)       # last size of the image area
        self.quiet = False      # True while the sliders are reset
        self.value_labels = []  # the small numbers next to the sliders
        self.build_window()

    # ---------- the layout ----------

    def build_window(self):
        self.root.title("Photo Editor")
        height = min(780, self.root.winfo_screenheight() - 120)   # fit small screens
        self.root.geometry("1150x%d" % height)
        self.root.minsize(950, 600)
        self.root.configure(bg=BG)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        # top bar: title + file name and size
        header = tk.Frame(self.root, bg=PANEL)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(header, text="Photo Editor", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(side="left", padx=12, pady=8)
        self.info = tk.Label(header, text="no image", bg=PANEL, fg=GREY)
        self.info.pack(side="right", padx=12)

        # left panel
        panel = tk.Frame(self.root, bg=PANEL, padx=10, pady=10)
        panel.grid(row=1, column=0, sticky="ns")

        # the image
        self.view = tk.Label(self.root, bg="#111111", fg=GREY, text="Open an image")
        self.view.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)
        self.view.bind("<Configure>", self.on_resize)

        # ---- file ----
        section(panel, "FILE")
        tk.Button(panel, text="Open image", bg=BUTTON, fg=TEXT, relief="flat",
                  command=self.open_image).pack(fill="x", pady=2)
        save_row = tk.Frame(panel, bg=PANEL)
        save_row.pack(fill="x")
        tk.Button(save_row, text="Save PNG", bg=BUTTON, fg=TEXT, relief="flat",
                  command=lambda: self.save_image("png")).pack(side="left", expand=True, fill="x", padx=(0, 2))
        tk.Button(save_row, text="Save JPG", bg=BUTTON, fg=TEXT, relief="flat",
                  command=lambda: self.save_image("jpg")).pack(side="left", expand=True, fill="x")

        # ---- sliders ----
        section(panel, "ADJUST (LIVE)")
        self.brightness = self.add_slider(panel, "Brightness", -100, 100)
        self.contrast = self.add_slider(panel, "Contrast", -100, 100)
        self.saturation = self.add_slider(panel, "Saturation", -100, 100)
        self.sharpness = self.add_slider(panel, "Sharpen", 0, 100)

        # ---- filters ----
        section(panel, "FILTERS")
        grid_buttons(panel, [
            ("Grayscale", lambda: self.apply(grayscale)),
            ("Negative", lambda: self.apply(negative)),
            ("Equalize", lambda: self.apply(equalize)),
            ("Median", lambda: self.apply(median)),
            ("Blur", lambda: self.apply(gaussian_blur)),
            ("Sharpen", lambda: self.apply(sharpen)),
            ("Edges", lambda: self.apply(sobel)),
            ("Cartoon", lambda: self.apply(cartoon)),
            ("Sketch", lambda: self.apply(sketch)),
        ], columns=3)

        # ---- edits ----
        section(panel, "EDIT")
        grid_buttons(panel, [
            ("Rotate left", lambda: self.apply(rotate_ccw)),
            ("Rotate right", lambda: self.apply(rotate_cw)),
            ("Flip H", lambda: self.apply(flip_h)),
            ("Flip V", lambda: self.apply(flip_v)),
            ("Resize", self.ask_resize),
            ("Undo", self.undo),
            ("Reset", self.reset),
        ], columns=3)

        self.root.bind("<Control-z>", lambda event: self.undo())

    def add_slider(self, parent, text, low, high):
        """One row: the name, the slider, and the value on the right."""
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=1)

        tk.Label(row, text=text, bg=PANEL, fg=TEXT, width=10, anchor="w").pack(side="left")

        slider = tk.Scale(row, from_=low, to=high, orient="horizontal", showvalue=False,
                          bg=PANEL, fg=TEXT, highlightthickness=0, troughcolor=BUTTON,
                          sliderlength=20, width=10, command=self.preview)
        slider.pack(side="left", fill="x", expand=True)
        slider.set(0)   # start in the middle

        value = tk.Label(row, text="0", bg=PANEL, fg=GREY, width=4, anchor="e")
        value.pack(side="left")
        self.value_labels.append((slider, value))
        return slider

    # ---------- open, save, show ----------

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
        if not path:
            return
        img = read_image(path)
        if img is None:
            self.info.configure(text="could not open that file")
            return
        self.original = img
        self.image = img.copy()
        self.history = []
        self.name = os.path.basename(path)
        self.reset_sliders()
        self.show(self.image)

    def save_image(self, extension):
        """Save what you see on the screen (sliders included)."""
        if self.image is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension="." + extension,
            filetypes=[(extension.upper(), "*." + extension)])
        if path:
            write_image(path, self.current())

    def show(self, img):
        """Fit the image inside the window and draw it."""
        self.shown = img
        h, w = img.shape[:2]
        box_w = max(self.view.winfo_width(), 320)
        box_h = max(self.view.winfo_height(), 320)
        scale = min(box_w / w, box_h / h, 1.0)
        small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self.tk_image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.view.configure(image=self.tk_image, text="")
        self.info.configure(text="%s - %d x %d px" % (self.name, w, h))

    def on_resize(self, event):
        """Draw the image again when the window gets a new size."""
        if self.shown is None:
            return
        if abs(event.width - self.box[0]) > 30 or abs(event.height - self.box[1]) > 30:
            self.box = (event.width, event.height)
            self.show(self.shown)

    # ---------- sliders ----------

    def current(self):
        """The image with the four sliders applied."""
        return adjust(self.image,
                      self.brightness.get(),
                      (self.contrast.get() + 100) / 100,
                      (self.saturation.get() + 100) / 100,
                      self.sharpness.get() / 100)

    def preview(self, value=None):
        """Live preview while a slider moves."""
        self.update_values()
        if self.quiet or self.image is None:
            return
        self.show(self.current())

    def update_values(self):
        """Write the number next to every slider."""
        for slider, label in self.value_labels:
            label.configure(text=slider.get())

    def reset_sliders(self):
        """Put the four sliders back to zero."""
        self.quiet = True
        for slider, label in self.value_labels:
            slider.set(0)
        self.quiet = False
        self.update_values()

    # ---------- buttons ----------

    def apply(self, func):
        """Run a filter or an edit on what you see now."""
        if self.image is None:
            return
        self.history.append(self.image.copy())
        if len(self.history) > 10:
            self.history.pop(0)
        self.image = func(self.current())
        self.reset_sliders()
        self.show(self.image)

    def undo(self):
        if not self.history:
            return
        self.image = self.history.pop()
        self.reset_sliders()
        self.show(self.image)

    def reset(self):
        if self.original is None:
            return
        self.history = []
        self.image = self.original.copy()
        self.reset_sliders()
        self.show(self.image)

    def ask_resize(self):
        if self.image is None:
            return
        width = simpledialog.askinteger("Resize", "New width in pixels:",
                                        initialvalue=self.image.shape[1])
        if not width or width < 10:
            return
        height = int(self.image.shape[0] * width / self.image.shape[1])   # same shape
        self.history.append(self.image.copy())
        self.image = cv2.resize(self.current(), (width, height))
        self.reset_sliders()
        self.show(self.image)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
