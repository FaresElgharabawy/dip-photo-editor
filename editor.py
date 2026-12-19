import os
import queue
import shutil
import subprocess
import tempfile
import threading

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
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


def paper_quad(img):
    corners = page_corners(img)
    if corners is not None:
        return corners, True
    height, width = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    paper = ((hsv[:, :, 1] < 95) & (hsv[:, :, 2] > 105)).astype(np.uint8) * 255
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(paper)
    best = 0
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] > best:
            best = int(stats[index, cv2.CC_STAT_AREA])
    if best < 0.15 * height * width:
        return None, False
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) == best:
            sheet = (labels == index).astype(np.uint8) * 255
    contours, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return box.astype(np.float32), True


def page_geometry(img):
    quad, found = paper_quad(img)
    if quad is None:
        return None
    top_left, top_right, bottom_right, bottom_left = order_corners(quad)
    width = int(max(np.linalg.norm(bottom_right - bottom_left), np.linalg.norm(top_right - top_left)))
    height = int(max(np.linalg.norm(top_right - bottom_right), np.linalg.norm(top_left - bottom_left)))
    if width < 60 or height < 60:
        return None
    source = np.array([top_left, top_right, bottom_right, bottom_left], np.float32)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    return cv2.getPerspectiveTransform(source, target), width, height


def sheet_region(warped):
    height, width = warped.shape[:2]
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    sheet = ((hsv[:, :, 1] < 110) & (hsv[:, :, 2] > 90)).astype(np.uint8) * 255
    count, labels, stats, centres = cv2.connectedComponentsWithStats(sheet)
    best = 0
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] > best:
            best = int(stats[index, cv2.CC_STAT_AREA])
    if best < 0.35 * width * height:
        return None
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) == best:
            keep = (labels == index).astype(np.uint8) * 255
    filled = keep.copy()
    pad = np.zeros((height + 2, width + 2), np.uint8)
    cv2.floodFill(filled, pad, (0, 0), 255)
    keep = cv2.bitwise_or(keep, cv2.bitwise_not(filled))
    return cv2.dilate(keep, np.ones((9, 9), np.uint8))


def warp_paper(img):
    geometry = page_geometry(img)
    if geometry is None:
        return img.copy()
    matrix, width, height = geometry
    warped = cv2.warpPerspective(img, matrix, (width, height), flags=cv2.INTER_CUBIC)
    keep = sheet_region(warped)
    if keep is not None:
        warped[keep == 0] = (255, 255, 255)
    return warped


def scan_binarize(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    short = min(height, width)
    k = max(25, short // 25)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3.0)
    flat = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    low, high = np.percentile(flat, (2, 99))
    stretched = np.clip((flat.astype(np.float32) - low) * 255.0 / max(float(high - low), 1.0), 0, 255).astype(np.uint8)
    level, _ = cv2.threshold(stretched, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binary = cv2.threshold(stretched, level, 255, cv2.THRESH_BINARY)
    ratio = float((binary < 128).mean())
    if 0.005 <= ratio <= 0.35:
        return binary, ratio, 0
    block = max(15, (short // 20) | 1)
    alt = cv2.adaptiveThreshold(stretched, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, block, 6)
    alt_ratio = float((alt < 128).mean())
    if 0.005 <= alt_ratio <= 0.35:
        return alt, alt_ratio, 1
    page = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(stretched)
    return page, ratio, -1


def document_enhance(img):
    mask, ratio, mode = scan_binarize(img)
    geometry = page_geometry(img)
    if geometry is not None:
        matrix, width, height = geometry
        page = cv2.warpPerspective(img, matrix, (width, height), flags=cv2.INTER_LINEAR)
        flag = cv2.INTER_NEAREST if mode >= 0 else cv2.INTER_LINEAR
        mask = cv2.warpPerspective(mask, matrix, (width, height), flags=flag, borderValue=255)
        keep = sheet_region(page)
        if keep is not None:
            mask[keep == 0] = 255
    height, width = mask.shape[:2]
    band = max(4, int(0.03 * min(height, width)))
    mask[:band, :] = 255
    mask[-band:, :] = 255
    mask[:, :band] = 255
    mask[:, -band:] = 255
    ratio = float((mask < 128).mean())
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), ratio, mode


def blur_report(img):
    variance = float(cv2.Laplacian(to_gray(img), cv2.CV_64F).var())
    verdict = "sharp" if variance >= 100.0 else "blurry"
    return variance, verdict


def scratch_mask(img):
    base = cv2.medianBlur(img, 3)
    gray = to_gray(base)
    med = cv2.medianBlur(gray, 5)
    diff = gray.astype(np.int16) - med.astype(np.int16)
    mask = (((diff > 15) | (diff < -15)).astype(np.uint8)) * 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def scratch_count(img):
    count, labels, stats, centres = cv2.connectedComponentsWithStats(scratch_mask(img))
    found = 0
    for index in range(1, count):
        if float(stats[index, cv2.CC_STAT_AREA]) >= 12.0:
            found += 1
    return found


def old_photo_restore(img):
    first = cv2.medianBlur(img, 3)
    mask = scratch_mask(img)
    second = cv2.inpaint(first, mask, 3, cv2.INPAINT_NS)
    third = cv2.medianBlur(second, 3)
    lab = cv2.cvtColor(third, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    low, high = np.percentile(lightness, (1, 99))
    stretch = np.clip((lightness - low) * 255.0 / max(float(high - low), 1.0), 0, 255).astype(np.uint8)
    stretch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(stretch)
    soft = cv2.GaussianBlur(stretch, (0, 0), 1.2)
    lab[:, :, 0] = cv2.addWeighted(stretch, 1.9, soft, -0.9, 0)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    planes = cv2.split(out.astype(np.float32))
    means = [float(plane.mean()) for plane in planes]
    average = sum(means) / 3.0
    return cv2.merge([np.clip(plane * (average / max(mean, 1.0)), 0, 255).astype(np.uint8)
                      for plane, mean in zip(planes, means)])


def fruit_skin(img):
    smooth = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    level = float(np.median(hsv[:, :, 2][hsv[:, :, 1] > 85]))
    skin = ((hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 0.6 * level)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return skin


def fruit_mask(img):
    height, width = img.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    skin = fruit_skin(img)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(skin)
    body = np.zeros_like(skin)
    for index in range(1, count):
        if float(stats[index, cv2.CC_STAT_AREA]) >= 0.012 * height * width:
            body[labels == index] = 255
    holes = (body == 0).astype(np.uint8)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(holes)
    filled = body.copy()
    bright = float(np.median(hsv[:, :, 2][skin > 0]))
    for index in range(1, count):
        left = stats[index, cv2.CC_STAT_LEFT]
        top = stats[index, cv2.CC_STAT_TOP]
        wide = stats[index, cv2.CC_STAT_WIDTH]
        high = stats[index, cv2.CC_STAT_HEIGHT]
        area = float(stats[index, cv2.CC_STAT_AREA])
        edge = left <= 0 or top <= 0 or left + wide >= width or top + high >= height
        if edge and area > 0.05 * height * width:
            continue
        patch = labels == index
        if float(hsv[:, :, 2][patch].mean()) < 0.78 * bright:
            continue
        filled[patch] = 255
    return filled


def fruit_damage(img):
    height, width = img.shape[:2]
    scale = min(height, width)
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    left = lab[:, :, 1] - 128.0
    right = lab[:, :, 2] - 128.0
    chroma = np.sqrt(left * left + right * right)
    purity = chroma / np.maximum(lightness, 1.0)
    mask = fruit_mask(img)
    body = mask > 0
    if int(body.sum()) == 0:
        body = np.ones((height, width), bool)
        mask = np.full((height, width), 255, np.uint8)
    fruit_chroma = float(np.median(chroma[body & (chroma > np.percentile(chroma[body], 60))]))
    fruit_purity = float(np.median(purity[body & (purity > np.percentile(purity[body], 60))]))
    fruit_light = float(np.median(lightness[body]))
    fruit_left = float(np.median(left[body]))
    fruit_right = float(np.median(right[body]))
    spread = np.sqrt((lightness - fruit_light) ** 2 + (left - fruit_left) ** 2 + (right - fruit_right) ** 2)
    typical = float(np.median(spread[body]))
    wobble = float(np.median(np.abs(spread[body] - typical)))
    apart = max(20.0, typical + 3.0 * wobble)
    rim = max(3, int(0.02 * scale))
    core = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1)))
    colour = chroma / max(fruit_chroma, 1.0)
    tone = purity / max(fruit_purity, 0.001)
    mould = colour < 0.55
    rot = (colour < 0.80) & (tone < 0.90)
    dark = (lightness < 0.80 * fruit_light) & (tone < 0.72)
    off = (spread > apart) & ((lightness < 0.95 * fruit_light) | (colour < 0.75))
    spots = (((mould | rot | dark | off) & (core > 0)).astype(np.uint8)) * 255
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, disc)
    spots = cv2.morphologyEx(spots, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    least = max(200.0, 0.012 * float(body.sum()))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(spots)
    clean = np.zeros_like(spots)
    for index in range(1, count):
        if float(stats[index, cv2.CC_STAT_AREA]) >= least:
            clean[labels == index] = 255
    percent = 100.0 * float((clean > 0).sum()) / max(float(body.sum()), 1.0)
    out = img.copy()
    count, labels, stats, centres = cv2.connectedComponentsWithStats(clean)
    found = 0
    for index in range(1, count):
        spot_left = int(stats[index, cv2.CC_STAT_LEFT])
        spot_top = int(stats[index, cv2.CC_STAT_TOP])
        spot_wide = int(stats[index, cv2.CC_STAT_WIDTH])
        spot_high = int(stats[index, cv2.CC_STAT_HEIGHT])
        cv2.rectangle(out, (spot_left, spot_top), (spot_left + spot_wide, spot_top + spot_high), (0, 0, 255), 2)
        found += 1
    cv2.putText(out, 'damaged %.1f%%' % percent, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out, percent, found


SD_CLI = os.environ.get("SD_CLI", r"C:\qwen\sd-cli.exe")
SD_MODEL = os.environ.get("SD_MODEL", r"C:\qwen\models\Qwen-Image-2.1-Turbo-AD-Q4_K.gguf")
SD_LLM = os.environ.get("SD_LLM", r"C:\qwen\models\Qwen3VL-8B-Instruct-Q4_K_M.gguf")
SD_VISION = os.environ.get("SD_VISION", r"C:\qwen\models\mmproj-Qwen3VL-8B-Instruct-F16.gguf")
SD_VAE = os.environ.get("SD_VAE", r"C:\qwen\models\qwen_image_2.1_vae_bf16.safetensors")
SD_SIGMAS = "qwen-image-2.1-turbo"
SD_TIMEOUT = 900


def sd_check():
    if not os.path.isfile(SD_CLI):
        raise RuntimeError("sd-cli was not found at " + SD_CLI +
                           ".\n\nSet SD_CLI to its full path, or put sd-cli.exe in C:\\qwen.")
    missing = [path for path in (SD_MODEL, SD_LLM, SD_VAE) if not os.path.isfile(path)]
    if missing:
        raise RuntimeError("These model files are missing:\n\n" + "\n".join(missing) +
                           "\n\nSet SD_MODEL, SD_LLM and SD_VAE, or put the files in C:\\qwen\\models.")


def sd_command(prompt, references, width, height, out):
    command = [SD_CLI,
               "--diffusion-model", SD_MODEL,
               "--vae", SD_VAE,
               "--llm", SD_LLM]
    if references:
        command += ["--llm_vision", SD_VISION]
    command += ["--params-backend", "te=disk,diffusion=disk,vae=cpu",
                "--offload-to-cpu",
                "--vae-tiling", "--vae-tile-size", "512",
                "--cfg-scale", "1",
                "--sampling-method", "euler",
                "--steps", "8",
                "--sigmas", SD_SIGMAS,
                "-W", str(width), "-H", str(height),
                "-p", prompt,
                "-o", out]
    for reference in references:
        command += ["-r", reference]
    return command


def sd_size(img):
    height, width = img.shape[:2]
    scale = min(1.0, 1024.0 / max(height, width))
    width = max(256, int(round(width * scale / 32.0)) * 32)
    height = max(256, int(round(height * scale / 32.0)) * 32)
    return width, height


def sd_generate(prompt, images, width, height, tell):
    sd_check()
    folder = tempfile.mkdtemp(prefix="qwen_")
    try:
        references = []
        for index, img in enumerate(images):
            path = os.path.join(folder, "ref%d.png" % (index + 1))
            write_image(path, img)
            references.append(path)
        out = os.path.join(folder, "out.png")
        tell("running sd-cli, %d x %d" % (width, height))
        try:
            finished = subprocess.run(sd_command(prompt, references, width, height, out),
                                      capture_output=True, text=True, timeout=SD_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise RuntimeError("sd-cli did not finish in " + str(SD_TIMEOUT // 60) + " minutes")
        except OSError as error:
            raise RuntimeError("could not start sd-cli: " + str(error))
        if finished.returncode != 0:
            lines = (finished.stderr or finished.stdout or "").strip().splitlines()
            raise RuntimeError("sd-cli stopped with code " + str(finished.returncode) + ":\n" +
                               "\n".join(lines[-8:]))
        if not os.path.isfile(out):
            raise RuntimeError("sd-cli finished but wrote no image")
        result = read_image(out)
        if result is None:
            raise RuntimeError("sd-cli wrote a file that is not an image")
        return result
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def qwen_text_to_image(prompt, tell):
    return sd_generate(prompt, [], 1024, 1024, tell)


def qwen_edit(img, prompt, tell):
    width, height = sd_size(img)
    return sd_generate(prompt, [img], width, height, tell)


def qwen_multi(images, prompt, tell):
    width, height = sd_size(images[0])
    tell("building from %d reference images" % len(images))
    return sd_generate(prompt, images, width, height, tell)


def grid_buttons(parent, items, columns=2, width=11):
    box = tk.Frame(parent, bg=PANEL)
    box.pack(fill="x")
    buttons = []
    for index, (text, command) in enumerate(items):
        button = tk.Button(box, text=text, width=width, bg=BUTTON, fg=TEXT,
                           activebackground=ACCENT, activeforeground="white",
                           relief="flat", command=command)
        button.grid(row=index // columns, column=index % columns, padx=2, pady=2)
        buttons.append(button)
    return buttons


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
        self.scale = 1.0
        self.offset = (0, 0)
        self.ai_busy = False
        self.ai_queue = queue.Queue()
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

        section(panel, "APPLICATIONS")
        grid_buttons(panel, [
            ("Doc scan", self.run_document),
            ("Restore", self.run_restore),
            ("Fruit", self.run_fruit),
        ], columns=3)
        self.report = tk.Label(panel, text="press an application button to see its report",
                               bg=PANEL, fg=GREY, wraplength=238, justify="left")
        self.report.pack(anchor="w")

        section(panel, "AI (QWEN)")
        self.ai_buttons = grid_buttons(panel, [
            ("Text to image", self.run_text_to_image),
            ("AI edit", self.run_ai_edit),
            ("AI multi", self.run_ai_multi),
        ], columns=1, width=18)
        self.ai_status = tk.Label(panel, text="local Qwen-Image-2.1-Turbo through sd-cli",
                                  bg=PANEL, fg=GREY, wraplength=238, justify="left")
        self.ai_status.pack(anchor="w")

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
        height = int(self.image.shape[0] * width / self.image.shape[1])
        self.history.append(self.image.copy())
        self.image = cv2.resize(self.current(), (width, height))
        self.reset_sliders()
        self.show(self.image)

    def run_document(self):
        if self.image is None:
            return
        base = self.current()
        found = page_corners(base) is not None
        variance, verdict = blur_report(base)
        self.history.append(self.image.copy())
        if len(self.history) > 10:
            self.history.pop(0)
        self.image, ratio, mode = document_enhance(base)
        self.reset_sliders()
        self.show(self.image)
        if found:
            page = "page outline found and flattened"
        else:
            page = "no page outline found, shadow and contrast only"
        if mode < 0:
            ink = "ink %.1f%% (grey fallback)"
        else:
            ink = "ink %.1f%%"
        self.report.configure(text="Laplacian variance %.0f: %s. %s, " % (variance, verdict, page) + ink % (100.0 * ratio))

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
        self.reset_sliders()
        self.show(self.image)
        self.report.configure(text="damaged area %.1f%% of the fruit, %d spot(s) boxed" % (percent, spots))

    def start_ai(self, job, note):
        if self.ai_busy:
            return
        self.ai_busy = True
        for button in self.ai_buttons:
            button.configure(state="disabled")
        self.ai_status.configure(text=note)
        threading.Thread(target=self.ai_worker, args=(job,), daemon=True).start()
        self.root.after(200, self.ai_poll)

    def ai_worker(self, job):
        try:
            result = job()
        except Exception as error:
            self.ai_queue.put(("error", str(error)))
            return
        self.ai_queue.put(("done", result))

    def tell(self, message):
        self.ai_queue.put(("status", message))

    def ai_poll(self):
        while True:
            try:
                kind, payload = self.ai_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.ai_status.configure(text=payload)
                continue
            if kind == "error":
                self.ai_failed(payload)
            else:
                self.ai_done(payload)
            return
        if self.ai_busy:
            self.root.after(200, self.ai_poll)

    def ai_failed(self, message):
        self.ai_busy = False
        for button in self.ai_buttons:
            button.configure(state="normal")
        self.ai_status.configure(text="stopped")
        messagebox.showerror("Qwen", message, parent=self.root)

    def ai_done(self, result):
        self.ai_busy = False
        for button in self.ai_buttons:
            button.configure(state="normal")
        self.ai_status.configure(text="done - %d x %d px" % (result.shape[1], result.shape[0]))
        if self.image is None:
            self.original = result
            self.image = result.copy()
            self.history = []
            self.name = "qwen.png"
            self.reset_sliders()
            self.show(self.image)
            return
        self.apply(lambda image: result)

    def run_text_to_image(self):
        text = simpledialog.askstring("Text to image", "Describe the image:", parent=self.root)
        if not text:
            return
        try:
            sd_check()
        except RuntimeError as error:
            messagebox.showerror("Qwen", str(error), parent=self.root)
            return
        self.start_ai(lambda: qwen_text_to_image(text, self.tell), "starting sd-cli")

    def run_ai_edit(self):
        if self.image is None:
            self.ai_status.configure(text="open an image first")
            return
        text = simpledialog.askstring("AI edit", "What should change?", parent=self.root)
        if not text:
            return
        try:
            sd_check()
        except RuntimeError as error:
            messagebox.showerror("Qwen", str(error), parent=self.root)
            return
        base = self.current()
        self.start_ai(lambda: qwen_edit(base, text, self.tell), "starting sd-cli")

    def run_ai_multi(self):
        paths = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
        if not paths:
            return
        paths = list(paths)[:10]
        text = simpledialog.askstring("AI multi", "What should the model build from these references?",
                                      parent=self.root)
        if not text:
            return
        try:
            sd_check()
        except RuntimeError as error:
            messagebox.showerror("Qwen", str(error), parent=self.root)
            return
        images = []
        for path in paths:
            img = read_image(path)
            if img is not None:
                images.append(img)
        if not images:
            self.ai_status.configure(text="could not read those files")
            return
        self.start_ai(lambda: qwen_multi(images, text, self.tell), "starting sd-cli")

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
