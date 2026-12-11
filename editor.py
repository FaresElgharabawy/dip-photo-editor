import os

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, simpledialog
from PIL import Image, ImageTk

BG = "#1b1c20"
PANEL = "#22242a"
BUTTON = "#33363f"
TEXT = "#e6e6e6"
GREY = "#8b93a1"
ACCENT = "#4a90d9"


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, img):
    ok, buffer = cv2.imencode(os.path.splitext(path)[1], img)
    if ok:
        buffer.tofile(path)


def grayscale(img):
    return cv2.cvtColor(to_gray(img), cv2.COLOR_GRAY2BGR)


def negative(img):
    return 255 - img


def equalize(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return cv2.cvtColor(cv2.merge([h, s, cv2.equalizeHist(v)]), cv2.COLOR_HSV2BGR)


def median(img):
    return cv2.medianBlur(img, 3)


def gaussian_blur(img):
    return cv2.GaussianBlur(img, (5, 5), 0)


def sharpen(img):
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.5, blurred, -0.5, 0)


def sobel(img):
    gray = to_gray(img)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    edges = np.clip(magnitude, 0, 255).astype(np.uint8)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def cartoon(img):
    flat = cv2.GaussianBlur(cv2.medianBlur(img, 7), (15, 15), 0)
    edges = to_gray(sobel(flat))
    limit = max(40, int(edges.max() * 0.25))
    out = flat.copy()
    out[edges > limit] = (20, 20, 20)
    return out


def sketch(img):
    gray = to_gray(img)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    pencil = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(pencil, cv2.COLOR_GRAY2BGR)


def adjust(img, brightness, contrast, saturation, sharp_amount):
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
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def rotate_ccw(img):
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def flip_h(img):
    return cv2.flip(img, 1)


def flip_v(img):
    return cv2.flip(img, 0)


def spectrum(img):
    gray = to_gray(img).astype(np.float32)
    shifted = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(shifted))
    low = float(magnitude.min())
    span = max(float(magnitude.max()) - low, 1e-6)
    magnitude = (magnitude - low) / span
    scaled = np.clip(magnitude ** 2.0 * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)


def ideal_filter(img, radius, keep_low):
    gray = to_gray(img).astype(np.float32)
    h, w = gray.shape
    rows = np.arange(h).reshape(-1, 1) - h // 2
    cols = np.arange(w).reshape(1, -1) - w // 2
    distance = np.sqrt(rows ** 2.0 + cols ** 2.0)
    inside = distance <= max(1.0, float(radius))
    mask = inside if keep_low else np.logical_not(inside)
    shifted = np.fft.fftshift(np.fft.fft2(gray))
    result = np.real(np.fft.ifft2(np.fft.ifftshift(shifted * mask)))
    if keep_low:
        result = np.clip(result, 0, 255)
    else:
        result = np.abs(result)
        top = float(np.percentile(result, 99.0))
        result = np.clip(result / max(top, 1.0) * 255.0, 0, 255)
    result = result.astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def ideal_lowpass(img, radius):
    return ideal_filter(img, radius, True)


def ideal_highpass(img, radius):
    return ideal_filter(img, radius, False)


def threshold_image(img, value):
    _, binary = cv2.threshold(to_gray(img), int(value), 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def otsu_value(img):
    value, _ = cv2.threshold(to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(value)


def otsu_threshold(img):
    _, binary = cv2.threshold(to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def region_growing(img, seed, tolerance):
    gray = to_gray(img).astype(np.float32)
    h, w = gray.shape
    x = min(max(int(seed[0]), 0), w - 1)
    y = min(max(int(seed[1]), 0), h - 1)
    region = np.zeros((h, w), np.uint8)
    region[y, x] = 1
    for step in range(20):
        mean = float(gray[region > 0].mean())
        close = (np.abs(gray - mean) <= float(tolerance)).astype(np.uint8)
        mask = np.zeros((h + 2, w + 2), np.uint8)
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        cv2.floodFill(close, mask, (x, y), 2, 0, 0, flags)
        grown = mask[1:-1, 1:-1] > 0
        if grown.sum() == 0 or grown.sum() == int((region > 0).sum()):
            break
        region = grown.astype(np.uint8)
    inside = region > 0
    out = cv2.cvtColor(gray.astype(np.uint8) // 3, cv2.COLOR_GRAY2BGR)
    out[inside] = img[inside]
    return out


def kmeans_segmentation(img, k):
    k = int(max(2, min(int(k), 12)))
    data = img.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    return centers[labels.flatten()].reshape(img.shape)


def page_corners(img):
    height, width = img.shape[:2]
    factor = min(1.0, 900.0 / max(height, width))
    if factor < 1.0:
        small = cv2.resize(img, (max(1, int(width * factor)), max(1, int(height * factor))))
    else:
        small = img
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    least = 0.2 * gray.shape[0] * gray.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) >= least:
            return approx.reshape(4, 2).astype(np.float32) / factor
    return None


def order_corners(points):
    ordered = np.zeros((4, 2), np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(diffs)]
    ordered[3] = points[np.argmax(diffs)]
    return ordered


def flatten_page(img):
    corners = page_corners(img)
    if corners is None:
        return img.copy()
    top_left, top_right, bottom_right, bottom_left = order_corners(corners)
    width = int(max(np.linalg.norm(bottom_right - bottom_left), np.linalg.norm(top_right - top_left)))
    height = int(max(np.linalg.norm(top_right - bottom_right), np.linalg.norm(top_left - bottom_left)))
    if width < 40 or height < 40:
        return img.copy()
    source = np.array([top_left, top_right, bottom_right, bottom_left], np.float32)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(img, matrix, (width, height))


def remove_shadow(img):
    planes = []
    for channel in cv2.split(img):
        background = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        background = cv2.GaussianBlur(background, (0, 0), 21)
        planes.append(cv2.divide(channel, np.maximum(background, 1), scale=255))
    return cv2.merge(planes)


def document_enhance(img):
    flat = remove_shadow(flatten_page(img))
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 12, 7, 21)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    soft = cv2.GaussianBlur(gray, (0, 0), 1.5)
    sharp = cv2.addWeighted(gray, 1.7, soft, -0.7, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def blur_report(img):
    variance = float(cv2.Laplacian(to_gray(img), cv2.CV_64F).var())
    verdict = "sharp" if variance >= 100.0 else "blurry"
    return variance, verdict


def scratch_mask(img):
    gray = cv2.medianBlur(to_gray(img), 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, mask = cv2.threshold(top_hat, 40, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def scratch_count(img):
    count, labels, stats, centres = cv2.connectedComponentsWithStats(scratch_mask(img))
    found = 0
    for index in range(1, count):
        if float(stats[index, cv2.CC_STAT_AREA]) >= 25.0:
            found += 1
    return found


def old_photo_restore(img):
    denoised = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
    repaired = cv2.inpaint(denoised, scratch_mask(denoised), 3, cv2.INPAINT_TELEA)
    lab = cv2.cvtColor(repaired, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lightness)
    lifted = cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)
    soft = cv2.GaussianBlur(lifted, (0, 0), 2)
    sharp = cv2.addWeighted(lifted, 1.6, soft, -0.6, 0)
    hsv = cv2.cvtColor(sharp, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.4, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.05 + 6, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def touches_border(contour, width, height):
    points = contour.reshape(-1, 2)
    if points.size == 0:
        return False
    near_x = (points[:, 0] <= 2) | (points[:, 0] >= width - 3)
    near_y = (points[:, 1] <= 2) | (points[:, 1] >= height - 3)
    return bool(np.any(near_x | near_y))


def fruit_mask(img):
    height, width = img.shape[:2]
    smooth = cv2.GaussianBlur(img, (7, 7), 0)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                             lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    body = (distance > 35.0).astype(np.uint8) * 255
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros((height, width), np.uint8)
    if not contours:
        return mask
    free = [contour for contour in contours if not touches_border(contour, width, height)]
    cv2.drawContours(mask, [max(free or contours, key=cv2.contourArea)], -1, 255, -1)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))


def fruit_damage(img):
    mask = fruit_mask(img)
    if int(mask.sum()) == 0:
        mask = np.full(img.shape[:2], 255, np.uint8)
    inner = cv2.erode(mask, np.ones((15, 15), np.uint8))
    if int(inner.sum()) == 0:
        inner = mask
    smooth = cv2.GaussianBlur(img, (7, 7), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    inside = inner > 0
    healthy = float(np.median(hsv[:, :, 2][inside]))
    dark = hsv[:, :, 2] < max(35.0, healthy * 0.68)
    coloured = hsv[:, :, 1] > 40
    spots = ((dark & coloured) & inside).astype(np.uint8) * 255
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    spots = cv2.morphologyEx(spots, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    fruit_area = float(inside.sum())
    percent = 100.0 * float((spots > 0).sum()) / max(fruit_area, 1.0)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(spots)
    edge = cv2.boundingRect(inner)
    out = img.copy()
    found = 0
    for index in range(1, count):
        area = float(stats[index, cv2.CC_STAT_AREA])
        if area < max(80.0, 0.003 * fruit_area):
            continue
        left = int(stats[index, cv2.CC_STAT_LEFT])
        top = int(stats[index, cv2.CC_STAT_TOP])
        wide = int(stats[index, cv2.CC_STAT_WIDTH])
        high = int(stats[index, cv2.CC_STAT_HEIGHT])
        if left <= edge[0] + 3 or top <= edge[1] + 3:
            continue
        if left + wide >= edge[0] + edge[2] - 3 or top + high >= edge[1] + edge[3] - 3:
            continue
        cv2.rectangle(out, (left, top), (left + wide, top + high), (0, 0, 255), 3)
        found += 1
    cv2.putText(out, "damaged %.1f%%" % percent, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return out, percent, found


def grid_buttons(parent, items, columns=2):
    box = tk.Frame(parent, bg=PANEL)
    box.pack(fill="x")
    for index, (text, command) in enumerate(items):
        button = tk.Button(box, text=text, width=11, bg=BUTTON, fg=TEXT,
                           activebackground=ACCENT, activeforeground="white",
                           relief="flat", command=command)
        button.grid(row=index // columns, column=index % columns, padx=2, pady=2)


def section(parent, text):
    tk.Label(parent, text=text, bg=PANEL, fg=GREY,
             font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(10, 2))


class ScrollPanel(tk.Frame):

    def __init__(self, parent, width):
        super().__init__(parent, bg=PANEL)
        self.canvas = tk.Canvas(self, bg=PANEL, highlightthickness=0, width=width)
        self.bar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=PANEL, padx=10, pady=10)
        self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self.fit_height)
        self.canvas.bind("<Configure>", self.fit_width)
        for widget in (self.canvas, self.inner):
            widget.bind("<MouseWheel>", self.scroll)
            widget.bind("<Button-4>", self.scroll)
            widget.bind("<Button-5>", self.scroll)

    def fit_height(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def fit_width(self, event):
        self.canvas.itemconfigure(self.window, width=event.width)

    def scroll(self, event):
        if getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            step = int(-1 * (event.delta / 120)) or -1
        self.canvas.yview_scroll(step, "units")


class App:

    def __init__(self, root):
        self.root = root
        self.original = None
        self.image = None
        self.shown = None
        self.history = []
        self.name = "no image"
        self.tk_image = None
        self.box = (0, 0)
        self.quiet = False
        self.value_labels = []
        self.seed = None
        self.grow_base = None
        self.scale = 1.0
        self.offset = (0, 0)
        self.build_window()

    def build_window(self):
        self.root.title("Photo Editor - CSE 281")
        height = min(820, self.root.winfo_screenheight() - 120)
        self.root.geometry("1180x%d" % height)
        self.root.minsize(980, 620)
        self.root.configure(bg=BG)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        header = tk.Frame(self.root, bg=PANEL)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(header, text="Photo Editor", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(side="left", padx=12, pady=8)
        self.info = tk.Label(header, text="no image", bg=PANEL, fg=GREY)
        self.info.pack(side="right", padx=12)

        self.panel = ScrollPanel(self.root, 268)
        self.panel.grid(row=1, column=0, sticky="ns")
        panel = self.panel.inner

        self.view = tk.Label(self.root, bg="#111111", fg=GREY, text="Open an image")
        self.view.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)
        self.view.bind("<Configure>", self.on_resize)
        self.view.bind("<Button-1>", self.on_click)

        section(panel, "FILE")
        tk.Button(panel, text="Open image", bg=BUTTON, fg=TEXT, relief="flat",
                  command=self.open_image).pack(fill="x", pady=2)
        save_row = tk.Frame(panel, bg=PANEL)
        save_row.pack(fill="x")
        tk.Button(save_row, text="Save PNG", bg=BUTTON, fg=TEXT, relief="flat",
                  command=lambda: self.save_image("png")).pack(side="left", expand=True, fill="x", padx=(0, 2))
        tk.Button(save_row, text="Save JPG", bg=BUTTON, fg=TEXT, relief="flat",
                  command=lambda: self.save_image("jpg")).pack(side="left", expand=True, fill="x")

        section(panel, "ADJUST (LIVE)")
        self.brightness = self.add_slider(panel, "Brightness", -100, 100)
        self.contrast = self.add_slider(panel, "Contrast", -100, 100)
        self.saturation = self.add_slider(panel, "Saturation", -100, 100)
        self.sharpness = self.add_slider(panel, "Sharpen", 0, 100)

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

        section(panel, "FREQUENCY DOMAIN (L9)")
        tk.Button(panel, text="Spectrum (FFT)", bg=BUTTON, fg=TEXT, relief="flat",
                  command=lambda: self.apply(spectrum)).pack(fill="x", pady=2)
        self.low_radius = self.add_slider(panel, "Low radius", 1, 300, 30,
                                          lambda v: self.tool_preview(ideal_lowpass, int(float(v))), 11)
        self.high_radius = self.add_slider(panel, "High radius", 1, 300, 20,
                                           lambda v: self.tool_preview(ideal_highpass, int(float(v))), 11)
        grid_buttons(panel, [
            ("Low-pass", lambda: self.apply(ideal_lowpass, int(float(self.low_radius.get())))),
            ("High-pass", lambda: self.apply(ideal_highpass, int(float(self.high_radius.get())))),
        ], columns=2)

        section(panel, "SEGMENTATION (L10)")
        self.threshold = self.add_slider(panel, "Threshold", 0, 255, 128,
                                        lambda v: self.tool_preview(threshold_image, int(float(v))), 11)
        self.otsu_label = tk.Label(panel, text="Otsu: press the button", bg=PANEL, fg=GREY)
        self.otsu_label.pack(anchor="w")
        grid_buttons(panel, [
            ("Apply", lambda: self.apply(threshold_image, int(float(self.threshold.get())))),
            ("Otsu", self.run_otsu),
        ], columns=2)
        self.tolerance = self.add_slider(panel, "Tolerance", 1, 80, 15, self.tolerance_preview, 11)
        self.grow_hint = tk.Label(panel, text="Region growing: pick a seed", bg=PANEL, fg=GREY)
        self.grow_hint.pack(anchor="w")
        grid_buttons(panel, [
            ("Region grow", self.start_grow),
        ], columns=1)
        self.k_value = self.add_slider(panel, "K", 2, 12, 4, None, 11)
        grid_buttons(panel, [
            ("K-means", lambda: self.apply(kmeans_segmentation, int(float(self.k_value.get())))),
        ], columns=1)

        section(panel, "BONUS (OUTSIDE CURRICULUM)")
        grid_buttons(panel, [
            ("Doc scan", self.run_document),
            ("Restore", self.run_restore),
            ("Fruit", self.run_fruit),
        ], columns=3)
        self.report = tk.Label(panel, text="press a bonus button to see its report",
                               bg=PANEL, fg=GREY, wraplength=238, justify="left")
        self.report.pack(anchor="w")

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

    def add_slider(self, parent, text, low, high, start=0, command=None, width=10):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=1)

        tk.Label(row, text=text, bg=PANEL, fg=TEXT, width=width, anchor="w").pack(side="left")

        slider = tk.Scale(row, from_=low, to=high, orient="horizontal", showvalue=False,
                          bg=PANEL, fg=TEXT, highlightthickness=0, troughcolor=BUTTON,
                          sliderlength=20, width=10, command=command or self.preview)
        slider.pack(side="left", fill="x", expand=True)
        slider.set(start)

        value = tk.Label(row, text=str(start), bg=PANEL, fg=GREY, width=4, anchor="e")
        value.pack(side="left")
        self.value_labels.append((slider, value, start))
        return slider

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
        self.seed = None
        self.grow_base = None
        self.reset_sliders()
        self.show(self.image)

    def save_image(self, extension):
        if self.image is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension="." + extension,
            filetypes=[(extension.upper(), "*." + extension)])
        if path:
            write_image(path, self.current())

    def show(self, img):
        self.shown = img
        h, w = img.shape[:2]
        box_w = max(self.view.winfo_width(), 320)
        box_h = max(self.view.winfo_height(), 320)
        scale = min(box_w / w, box_h / h, 1.0)
        self.scale = scale
        shown_w = max(1, int(w * scale))
        shown_h = max(1, int(h * scale))
        self.offset = ((box_w - shown_w) / 2.0, (box_h - shown_h) / 2.0)
        small = cv2.resize(img, (shown_w, shown_h))

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        self.tk_image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.view.configure(image=self.tk_image, text="")
        self.info.configure(text="%s - %d x %d px" % (self.name, w, h))

    def on_resize(self, event):
        if self.shown is None:
            return
        if abs(event.width - self.box[0]) > 30 or abs(event.height - self.box[1]) > 30:
            self.box = (event.width, event.height)
            self.show(self.shown)

    def current(self):
        return adjust(self.image,
                      self.brightness.get(),
                      (self.contrast.get() + 100) / 100,
                      (self.saturation.get() + 100) / 100,
                      self.sharpness.get() / 100)

    def preview(self, value=None):
        self.update_values()
        if self.quiet or self.image is None:
            return
        self.show(self.current())

    def tool_preview(self, func, value):
        self.update_values()
        if self.quiet or self.image is None:
            return
        self.show(func(self.image, value))

    def tolerance_preview(self, value=None):
        self.update_values()
        if self.quiet or self.grow_base is None or self.seed is None:
            return
        self.show(region_growing(self.grow_base, self.seed, int(float(self.tolerance.get()))))

    def update_values(self):
        for slider, label, start in self.value_labels:
            label.configure(text=slider.get())

    def reset_sliders(self):
        self.quiet = True
        for slider, label, start in self.value_labels:
            slider.set(start)
        self.quiet = False
        self.update_values()

    def apply(self, func, *args):
        if self.image is None:
            return
        self.history.append(self.image.copy())
        if len(self.history) > 10:
            self.history.pop(0)
        self.image = func(self.current(), *args)
        self.grow_base = None
        self.reset_sliders()
        self.show(self.image)

    def undo(self):
        if not self.history:
            return
        self.image = self.history.pop()
        self.grow_base = None
        self.reset_sliders()
        self.show(self.image)

    def reset(self):
        if self.original is None:
            return
        self.history = []
        self.image = self.original.copy()
        self.grow_base = None
        self.reset_sliders()
        self.show(self.image)

    def ask_resize(self):
        if self.image is None:
            return
        width = simpledialog.askinteger("Resize", "New width in pixels:",
                                        initialvalue=self.image.shape[1])
        if not width or width < 10:
            return
        height = int(self.image.shape[0] * width / self.image.shape[1])
        self.history.append(self.image.copy())
        self.image = cv2.resize(self.current(), (width, height))
        self.grow_base = None
        self.reset_sliders()
        self.show(self.image)

    def run_otsu(self):
        if self.image is None:
            return
        value = otsu_value(self.current())
        self.apply(otsu_threshold)
        self.otsu_label.configure(text="Otsu picked T = %d" % value)

    def start_grow(self):
        if self.image is None:
            return
        self.grow_base = self.image.copy()
        self.grow_hint.configure(text="Region growing: click the image")

    def on_click(self, event):
        if self.image is None or self.grow_base is None:
            return
        x = int((event.x - self.offset[0]) / self.scale)
        y = int((event.y - self.offset[1]) / self.scale)
        if not (0 <= x < self.image.shape[1] and 0 <= y < self.image.shape[0]):
            return
        self.seed = (x, y)
        self.history.append(self.image.copy())
        if len(self.history) > 10:
            self.history.pop(0)
        self.image = region_growing(self.grow_base, self.seed, int(float(self.tolerance.get())))
        self.grow_hint.configure(text="Region growing: seed %d, %d" % (x, y))
        self.show(self.image)

    def run_document(self):
        if self.image is None:
            return
        base = self.current()
        found = page_corners(base) is not None
        variance, verdict = blur_report(base)
        self.apply(document_enhance)
        if found:
            page = "page outline found and flattened"
        else:
            page = "no page outline found, shadow and contrast only"
        self.report.configure(text="Laplacian variance %.0f: %s. %s" % (variance, verdict, page))

    def run_restore(self):
        if self.image is None:
            return
        scratches = scratch_count(self.current())
        self.apply(old_photo_restore)
        self.report.configure(text="%d scratch area(s) repaired, contrast and colour lifted" % scratches)

    def run_fruit(self):
        if self.image is None:
            return
        self.history.append(self.image.copy())
        if len(self.history) > 10:
            self.history.pop(0)
        self.image, percent, spots = fruit_damage(self.current())
        self.grow_base = None
        self.reset_sliders()
        self.show(self.image)
        self.report.configure(text="damaged area %.1f%% of the fruit, %d spot(s) boxed" % (percent, spots))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
