import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import (
    QEvent,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QCursor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Design Tokens
# ---------------------------------------------------------------------------

C_BG = "#0c0d11"
C_CHROME = "#121318"
C_PANEL = "#16181f"
C_CARD = "#1d2028"
C_CARD_HOVER = "#252934"
C_CARD_ACTIVE = "#2b303d"
C_BORDER = "#242834"
C_BORDER_LIGHT = "#313748"
C_TEXT = "#edf0f5"
C_TEXT_SEC = "#98a1b2"
C_TEXT_MUTED = "#5f687a"
C_ACCENT = "#4f8cff"
C_ACCENT_HOVER = "#6b9fff"
C_ACCENT_SOFT = "#1b2842"
C_AI_START = "#7c5cff"
C_AI_END = "#4f8cff"
C_SUCCESS = "#38d399"
C_WARNING = "#f5b041"
C_DANGER = "#f06072"

IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_HISTORY = 20

# ---------------------------------------------------------------------------
# Image Processing Core
# ---------------------------------------------------------------------------

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def read_image(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img, quality=95):
    ext = os.path.splitext(path)[1].lower()
    if not ext:
        ext = ".png"
        path = path + ext
    params = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(quality)]
    ok, buffer = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Could not encode image as {ext}.")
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


FILTERS = [
    ("Grayscale", grayscale, "Colour to grey"),
    ("Negative", negative, "Invert tones"),
    ("Equalize", equalize, "Boost contrast"),
    ("Median", median, "Remove speckles"),
    ("Blur", gaussian_blur, "5x5 Gaussian"),
    ("Sharpen", sharpen, "Unsharp mask"),
    ("Edges", sobel, "Sobel gradient"),
    ("Cartoon", cartoon, "Flat ink style"),
    ("Sketch", sketch, "Pencil drawing"),
]


# ---------------------------------------------------------------------------
# Document Scan Core
# ---------------------------------------------------------------------------

def order_corners(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    ordered = pts[np.argsort(angles)]
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -tl_idx, axis=0)
    x = ordered[:, 0]
    y = ordered[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if signed_area < 0:
        ordered[[1, 3]] = ordered[[3, 1]]
    return ordered.astype(np.float32)


def _is_valid_quad(pts, img_area):
    quad = order_corners(pts)
    area = float(cv2.contourArea(quad))
    if not (0.10 * img_area <= area <= 0.995 * img_area):
        return False
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return False
    edges = [quad[(i + 1) % 4] - quad[i] for i in range(4)]
    lens = [float(np.linalg.norm(e)) for e in edges]
    if min(lens) < 20.0 or (min(lens) / max(max(lens), 1.0)) < 0.12:
        return False
    for i in range(4):
        prev_vec = -edges[(i - 1) % 4]
        next_vec = edges[i]
        denom = float(np.linalg.norm(prev_vec) * np.linalg.norm(next_vec))
        if denom <= 1e-6:
            return False
        cos_theta = float(np.dot(prev_vec, next_vec)) / denom
        if abs(cos_theta) > 0.85:
            return False
    return True


def paper_quad(img):
    if img is None or min(img.shape[:2]) < 60:
        return None
    h, w = img.shape[:2]
    work = downscale_max(img, 1000)
    wh, ww = work.shape[:2]
    sx = w / float(ww)
    sy = h / float(wh)
    work_area = float(ww * wh)

    def _scale_back(q):
        scaled = q.astype(np.float32).copy()
        scaled[:, 0] = np.clip(scaled[:, 0] * sx, 0, w - 1)
        scaled[:, 1] = np.clip(scaled[:, 1] * sy, 0, h - 1)
        return order_corners(scaled)

    # Pass 1: Canny edges and contours
    gray = to_gray(work)
    for blur_k, c_lo, c_hi, close_k in (
        ((5, 5), 50, 150, 5),
        ((9, 9), 30, 100, 7),
    ):
        blurred = cv2.GaussianBlur(gray, blur_k, 0)
        edges = cv2.Canny(blurred, c_lo, c_hi)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        for cnt in contours:
            if float(cv2.contourArea(cnt)) < 0.10 * work_area:
                break
            peri = cv2.arcLength(cnt, True)
            for eps in (0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and _is_valid_quad(approx, work_area):
                    return _scale_back(approx.reshape(4, 2))

    # Pass 2: Fallback to largest low-saturation bright region in HSV
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for s_max, v_min in (
        (65, max(120, int(np.percentile(v, 45)))),
        (90, max(100, int(np.percentile(v, 50)))),
    ):
        mask = ((s < s_max) & (v > v_min)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area < 0.10 * work_area:
            continue
        if area > 0.96 * work_area:
            return None
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.04, 0.05, 0.07):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and _is_valid_quad(approx, work_area):
                return _scale_back(approx.reshape(4, 2))
        box = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
        box_area = max(1.0, float(cv2.contourArea(box)))
        if area / box_area >= 0.65:
            box[:, 0] = np.clip(box[:, 0], 0, ww - 1)
            box[:, 1] = np.clip(box[:, 1], 0, wh - 1)
            if _is_valid_quad(box, work_area):
                return _scale_back(box)

    return None


def page_corners(img, margin=0.03):
    quad = paper_quad(img)
    if quad is None:
        return None, False
    h, w = img.shape[:2]
    center = quad.mean(axis=0, keepdims=True)
    grown = center + (quad - center) * (1.0 + float(margin))
    grown[:, 0] = np.clip(grown[:, 0], 0, w - 1)
    grown[:, 1] = np.clip(grown[:, 1], 0, h - 1)
    return order_corners(grown), True


def warp_paper(img, corners):
    pts = order_corners(corners)
    tl, tr, br, bl = pts
    out_w = max(32, int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))))
    out_h = max(32, int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))))
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(
        img, matrix, (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def flatten_lighting(channel):
    h, w = channel.shape[:2]
    scale = min(1.0, 1200.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            channel,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = channel
    sh, sw = small.shape[:2]
    k = max(15, min(41, int(round(max(sh, sw) * 0.025)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(11.0, k * 0.8))
    if scale < 1.0:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(channel, np.maximum(bg, 1), scale=255)


def scan_binarize(flat_gray):
    lo, hi = np.percentile(flat_gray, (2, 99))
    if hi - lo > 5:
        stretched = np.clip(
            (flat_gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255
        ).astype(np.uint8)
    else:
        stretched = flat_gray.copy()

    _, bw = cv2.threshold(stretched, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_ratio = float(np.mean(bw == 0))
    if 0.005 <= ink_ratio <= 0.35:
        return bw, ink_ratio, "Otsu"

    block = max(15, min(51, int(round(min(stretched.shape[:2]) * 0.03)) | 1))
    bw_adapt = cv2.adaptiveThreshold(
        stretched, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10
    )
    adapt_ink = float(np.mean(bw_adapt == 0))
    if 0.005 <= adapt_ink <= 0.35:
        return bw_adapt, adapt_ink, "Adaptive Gaussian"

    return stretched, float(np.mean(stretched < 160)), "Grayscale fallback"


def blur_report(img, threshold=100.0):
    small = downscale_max(img, 1000)
    gray = to_gray(small) if small.ndim == 3 else small
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    verdict = "Sharp" if variance >= threshold else "Blurry"
    return variance, verdict


def document_enhance(img, auto_crop=True, mode="bw", margin=0.03, custom_corners=None):
    if custom_corners is not None:
        work = warp_paper(img, custom_corners)
        outline_status = "Manual corners"
        page_detected = True
    elif auto_crop:
        corners, found = page_corners(img, margin=margin)
        if found:
            work = warp_paper(img, corners)
            outline_status = "Detected & warped"
            page_detected = True
        else:
            work = img.copy()
            outline_status = "Full frame"
            page_detected = False
    else:
        work = img.copy()
        outline_status = "Warp disabled"
        page_detected = False

    # Measure sharpness before binarization
    lap_var, verdict = blur_report(work)

    if mode == "color":
        b, g, r = cv2.split(work)
        flat_bgr = cv2.merge([flatten_lighting(b), flatten_lighting(g), flatten_lighting(r)])
        lab = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2LAB)
        l, a, b_ch = cv2.split(lab)
        lo, hi = np.percentile(l, (2, 99))
        if hi - lo > 5:
            l = np.clip((l.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        result = cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)
        ink_ratio = float(np.mean(to_gray(result) < 160))
        method = "Enhanced Color"
    elif mode == "gray":
        flat = flatten_lighting(to_gray(work))
        lo, hi = np.percentile(flat, (2, 99))
        if hi - lo > 5:
            stretched = np.clip((flat.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            stretched = flat.copy()
        result = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
        ink_ratio = float(np.mean(stretched < 160))
        method = "Clean Grayscale"
    else:
        flat = flatten_lighting(to_gray(work))
        scanned, ink_ratio, method = scan_binarize(flat)
        result = cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR)

    report = {
        "page_detected": page_detected,
        "outline_status": outline_status,
        "laplacian_var": lap_var,
        "sharpness_verdict": verdict,
        "ink_ratio": ink_ratio,
        "method": method,
        "output_size": (result.shape[1], result.shape[0]),
    }
    return result, report


# ---------------------------------------------------------------------------
# Old Photo Restoration Core
# ---------------------------------------------------------------------------

def scratch_mask(img, threshold=15, ksize=7):
    gray = to_gray(img) if img.ndim == 3 else img
    k = max(3, int(ksize) | 1)
    local_med = cv2.medianBlur(gray, k)
    mask = (cv2.absdiff(gray, local_med) > int(threshold)).astype(np.uint8) * 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)


def scratch_count(mask):
    if mask is None or not np.any(mask):
        return 0
    num_labels, _ = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)
    return max(0, int(num_labels) - 1)


def gray_world_balance(img):
    f = img.astype(np.float32)
    means = f.mean(axis=(0, 1))
    avg = float(means.mean())
    if avg < 1.0:
        return img.copy()
    gains = np.clip(avg / np.maximum(means, 1.0), 0.65, 1.5)
    return np.clip(f * gains[None, None, :], 0, 255).astype(np.uint8)


def old_photo_restore(
    img,
    threshold=15,
    contrast_strength=50,
    sharp_strength=40,
    white_balance=True,
):
    settled = cv2.medianBlur(img, 3)
    mask = scratch_mask(settled, threshold=threshold, ksize=7)
    areas = scratch_count(mask)
    coverage = float(np.mean(mask > 0))

    if areas > 0:
        repaired = cv2.inpaint(settled, mask, 3, cv2.INPAINT_NS)
    else:
        repaired = settled.copy()
    repaired = cv2.medianBlur(repaired, 3)

    lab = cv2.cvtColor(repaired, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    if contrast_strength > 0:
        lo, hi = np.percentile(l, (2, 98))
        if hi - lo > 5:
            l_st = np.clip((l.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        else:
            l_st = l.copy()
        clip_limit = 2.0 if contrast_strength <= 50 else 2.0 + ((contrast_strength - 50) / 50.0) * 2.0
        l_clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(l_st)
        if contrast_strength < 50:
            alpha = contrast_strength / 50.0
            l = cv2.addWeighted(l_clahe, alpha, l, 1.0 - alpha, 0)
        else:
            l = l_clahe

    if sharp_strength > 0:
        amount = sharp_strength / 100.0
        l_blur = cv2.GaussianBlur(l, (0, 0), 2.0)
        l = cv2.addWeighted(l, 1.0 + amount, l_blur, -amount, 0)

    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    if white_balance:
        out = gray_world_balance(out)

    report = {
        "scratches_repaired": areas,
        "mask_coverage": coverage,
        "threshold": int(threshold),
        "contrast_strength": int(contrast_strength),
        "sharp_strength": int(sharp_strength),
        "white_balance": bool(white_balance),
    }
    return out, report


def downscale_max(img, max_dim):
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / float(max(h, w))
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def bgr_to_qimage(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


def bgr_to_pixmap(img):
    return QPixmap.fromImage(bgr_to_qimage(img))


# ---------------------------------------------------------------------------
# Local Qwen AI Backend (sd-cli)
# ---------------------------------------------------------------------------

SD_CLI = os.environ.get("SD_CLI", r"C:\qwen\sd-cli.exe")
SD_MODEL = os.environ.get("SD_MODEL", r"C:\qwen\models\Qwen-Image-2.1-Turbo-AD-Q4_K.gguf")
SD_LLM = os.environ.get("SD_LLM", r"C:\qwen\models\Qwen3VL-8B-Instruct-Q4_K_M.gguf")
SD_VISION = os.environ.get("SD_VISION", r"C:\qwen\models\mmproj-Qwen3VL-8B-Instruct-F16.gguf")
SD_VAE = os.environ.get("SD_VAE", r"C:\qwen\models\qwen_image_2.1_vae_bf16.safetensors")
SD_SIGMAS = "qwen-image-2.1-turbo"
SD_TIMEOUT = 900


def sd_status_summary():
    items = [
        ("sd-cli.exe", SD_CLI, os.path.isfile(SD_CLI)),
        ("Diffusion model", SD_MODEL, os.path.isfile(SD_MODEL)),
        ("LLM encoder", SD_LLM, os.path.isfile(SD_LLM)),
        ("Vision projector", SD_VISION, os.path.isfile(SD_VISION)),
        ("VAE", SD_VAE, os.path.isfile(SD_VAE)),
    ]
    ready = items[0][2] and items[1][2] and items[2][2] and items[4][2]
    return ready, items


def sd_check():
    if not os.path.isfile(SD_CLI):
        raise RuntimeError(
            "sd-cli was not found at " + SD_CLI +
            ".\n\nSet SD_CLI to its full path, or put sd-cli.exe in C:\\qwen."
        )
    missing = [path for path in (SD_MODEL, SD_LLM, SD_VAE) if not os.path.isfile(path)]
    if missing:
        raise RuntimeError(
            "These model files are missing:\n\n" + "\n".join(missing) +
            "\n\nSet SD_MODEL, SD_LLM and SD_VAE, or put the files in C:\\qwen\\models."
        )


def sd_command(prompt, references, width, height, out):
    command = [
        SD_CLI,
        "--diffusion-model", SD_MODEL,
        "--vae", SD_VAE,
        "--llm", SD_LLM,
    ]
    if references:
        command += ["--llm_vision", SD_VISION]
    command += [
        "--params-backend", "te=disk,diffusion=disk,vae=cpu",
        "--offload-to-cpu",
        "--vae-tiling", "--vae-tile-size", "512",
        "--cfg-scale", "1",
        "--sampling-method", "euler",
        "--steps", "8",
        "--sigmas", SD_SIGMAS,
        "-W", str(width), "-H", str(height),
        "-p", prompt,
        "-o", out,
    ]
    for reference in references:
        command += ["-r", reference]
    return command


def sd_size(img):
    height, width = img.shape[:2]
    scale = min(1.0, 1024.0 / max(height, width))
    width = max(256, int(round(width * scale / 32.0)) * 32)
    height = max(256, int(round(height * scale / 32.0)) * 32)
    return width, height


def sd_generate(prompt, images, width, height, tell, cancel_event=None, proc_holder=None):
    sd_check()
    folder = tempfile.mkdtemp(prefix="qwen_")
    try:
        references = []
        for index, img in enumerate(images):
            path = os.path.join(folder, f"ref{index + 1}.png")
            write_image(path, img)
            references.append(path)
        out = os.path.join(folder, "out.png")
        tell(f"Running sd-cli · {width} × {height}")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                sd_command(prompt, references, width, height, out),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=flags,
            )
            if proc_holder is not None:
                proc_holder["proc"] = proc
        except OSError as error:
            raise RuntimeError("Could not start sd-cli: " + str(error))

        try:
            stdout, stderr = proc.communicate(timeout=SD_TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise RuntimeError(f"sd-cli did not finish in {SD_TIMEOUT // 60} minutes")

        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("__CANCELLED__")

        if proc.returncode != 0:
            lines = (stderr or stdout or "").strip().splitlines()
            raise RuntimeError(
                f"sd-cli stopped with code {proc.returncode}:\n" + "\n".join(lines[-8:])
            )
        if not os.path.isfile(out):
            raise RuntimeError("sd-cli finished but wrote no image")
        result = read_image(out)
        if result is None:
            raise RuntimeError("sd-cli wrote a file that is not an image")
        return result
    finally:
        if proc_holder is not None:
            proc_holder["proc"] = None
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------------------
# Crisp Vector Icons (QPainter — HiDPI safe, zero external assets)
# ---------------------------------------------------------------------------

def draw_icon(name, color=C_TEXT, size=20):
    pm = QPixmap(size * 2, size * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    s = size
    m = s * 0.18
    c = s * 0.5

    if name == "logo":
        grad = QLinearGradient(0, 0, s, s)
        grad.setColorAt(0.0, QColor(C_AI_START))
        grad.setColorAt(1.0, QColor(C_AI_END))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(1, 1, s - 2, s - 2), s * 0.28, s * 0.28)
        p.setPen(QPen(QColor("#ffffff"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(c, c), s * 0.22, s * 0.22)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QPointF(c + s * 0.17, c - s * 0.17), s * 0.05, s * 0.05)

    elif name == "adjust":
        for i, x_ratio in enumerate((0.28, 0.5, 0.72)):
            x = s * x_ratio
            p.drawLine(QPointF(x, s * 0.2), QPointF(x, s * 0.8))
            y_pos = (0.36, 0.62, 0.42)[i] * s
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(x, y_pos), s * 0.09, s * 0.09)
            p.setBrush(Qt.BrushStyle.NoBrush)

    elif name == "filters":
        # 3 overlapping sparkle/circle rings
        p.drawEllipse(QPointF(c, s * 0.37), s * 0.2, s * 0.2)
        p.drawEllipse(QPointF(s * 0.37, s * 0.60), s * 0.2, s * 0.2)
        p.drawEllipse(QPointF(s * 0.63, s * 0.60), s * 0.2, s * 0.2)

    elif name == "edit":
        p.drawLine(QPointF(s * 0.32, s * 0.18), QPointF(s * 0.32, s * 0.68))
        p.drawLine(QPointF(s * 0.32, s * 0.68), QPointF(s * 0.82, s * 0.68))
        p.drawLine(QPointF(s * 0.18, s * 0.32), QPointF(s * 0.68, s * 0.32))
        p.drawLine(QPointF(s * 0.68, s * 0.32), QPointF(s * 0.68, s * 0.82))

    elif name == "ai":
        path = QPainterPath()
        pts = [
            (c, s * 0.14), (c + s * 0.09, c - s * 0.09),
            (s * 0.86, c), (c + s * 0.09, c + s * 0.09),
            (c, s * 0.86), (c - s * 0.09, c + s * 0.09),
            (s * 0.14, c), (c - s * 0.09, c - s * 0.09),
        ]
        path.moveTo(*pts[0])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        path.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(path)
        p.setPen(QPen(QColor(color), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        sx, sy = s * 0.78, s * 0.23
        p.drawLine(QPointF(sx - 2, sy), QPointF(sx + 2, sy))
        p.drawLine(QPointF(sx, sy - 2), QPointF(sx, sy + 2))

    elif name == "open":
        path = QPainterPath()
        path.moveTo(m, s * 0.32)
        path.lineTo(s * 0.42, s * 0.32)
        path.lineTo(s * 0.50, s * 0.40)
        path.lineTo(s - m, s * 0.40)
        path.lineTo(s - m, s * 0.78)
        path.lineTo(m, s * 0.78)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "export":
        p.drawLine(QPointF(c, s * 0.20), QPointF(c, s * 0.62))
        p.drawLine(QPointF(c - s * 0.16, s * 0.46), QPointF(c, s * 0.62))
        p.drawLine(QPointF(c + s * 0.16, s * 0.46), QPointF(c, s * 0.62))
        path = QPainterPath()
        path.moveTo(s * 0.22, s * 0.66)
        path.lineTo(s * 0.22, s * 0.80)
        path.lineTo(s * 0.78, s * 0.80)
        path.lineTo(s * 0.78, s * 0.66)
        p.drawPath(path)

    elif name == "undo":
        p.drawArc(QRectF(s * 0.26, s * 0.34, s * 0.52, s * 0.44), 0 * 16, 155 * 16)
        p.drawLine(QPointF(s * 0.26, s * 0.42), QPointF(s * 0.18, s * 0.26))
        p.drawLine(QPointF(s * 0.26, s * 0.42), QPointF(s * 0.42, s * 0.38))

    elif name == "redo":
        p.drawArc(QRectF(s * 0.22, s * 0.34, s * 0.52, s * 0.44), 25 * 16, 155 * 16)
        p.drawLine(QPointF(s * 0.74, s * 0.42), QPointF(s * 0.82, s * 0.26))
        p.drawLine(QPointF(s * 0.74, s * 0.42), QPointF(s * 0.58, s * 0.38))

    elif name == "compare":
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.22, s * 0.68, s * 0.56), 2.5, 2.5)
        p.drawLine(QPointF(c, s * 0.14), QPointF(c, s * 0.86))
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.22, s * 0.34, s * 0.56), 2, 2)

    elif name == "reset":
        p.drawArc(QRectF(s * 0.22, s * 0.22, s * 0.56, s * 0.56), 45 * 16, 290 * 16)
        p.drawLine(QPointF(s * 0.72, s * 0.30), QPointF(s * 0.76, s * 0.16))
        p.drawLine(QPointF(s * 0.72, s * 0.30), QPointF(s * 0.58, s * 0.30))

    elif name == "rotate_l":
        p.drawArc(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52), 135 * 16, -270 * 16)
        p.drawLine(QPointF(s * 0.28, s * 0.35), QPointF(s * 0.20, s * 0.19))
        p.drawLine(QPointF(s * 0.28, s * 0.35), QPointF(s * 0.44, s * 0.32))

    elif name == "rotate_r":
        p.drawArc(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52), 45 * 16, 270 * 16)
        p.drawLine(QPointF(s * 0.72, s * 0.35), QPointF(s * 0.80, s * 0.19))
        p.drawLine(QPointF(s * 0.72, s * 0.35), QPointF(s * 0.56, s * 0.32))

    elif name == "flip_h":
        p.drawLine(QPointF(c, s * 0.16), QPointF(c, s * 0.84))
        left = QPolygonF([QPointF(s * 0.18, s * 0.30), QPointF(s * 0.40, c), QPointF(s * 0.18, s * 0.70)])
        right = QPolygonF([QPointF(s * 0.82, s * 0.30), QPointF(s * 0.60, c), QPointF(s * 0.82, s * 0.70)])
        p.setBrush(QColor(color))
        p.drawPolygon(left)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(right)

    elif name == "flip_v":
        p.drawLine(QPointF(s * 0.16, c), QPointF(s * 0.84, c))
        top = QPolygonF([QPointF(s * 0.30, s * 0.18), QPointF(c, s * 0.40), QPointF(s * 0.70, s * 0.18)])
        bot = QPolygonF([QPointF(s * 0.30, s * 0.82), QPointF(c, s * 0.60), QPointF(s * 0.70, s * 0.82)])
        p.setBrush(QColor(color))
        p.drawPolygon(top)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(bot)

    elif name == "image":
        p.drawRoundedRect(QRectF(s * 0.15, s * 0.22, s * 0.70, s * 0.56), 3.0, 3.0)
        p.drawEllipse(QPointF(s * 0.35, s * 0.40), s * 0.06, s * 0.06)
        path = QPainterPath()
        path.moveTo(s * 0.20, s * 0.74)
        path.lineTo(s * 0.42, s * 0.54)
        path.lineTo(s * 0.56, s * 0.66)
        path.lineTo(s * 0.68, s * 0.50)
        path.lineTo(s * 0.80, s * 0.74)
        p.drawPath(path)

    elif name == "lock":
        p.drawRoundedRect(QRectF(s * 0.25, s * 0.46, s * 0.50, s * 0.36), 2.5, 2.5)
        p.drawArc(QRectF(s * 0.33, s * 0.20, s * 0.34, s * 0.42), 0 * 16, 180 * 16)

    elif name == "unlock":
        p.drawRoundedRect(QRectF(s * 0.25, s * 0.46, s * 0.50, s * 0.36), 2.5, 2.5)
        p.drawArc(QRectF(s * 0.33, s * 0.20, s * 0.34, s * 0.42), 30 * 16, 150 * 16)

    elif name == "plus":
        p.drawLine(QPointF(c, s * 0.25), QPointF(c, s * 0.75))
        p.drawLine(QPointF(s * 0.25, c), QPointF(s * 0.75, c))

    elif name == "minus":
        p.drawLine(QPointF(s * 0.25, c), QPointF(s * 0.75, c))

    elif name == "close":
        p.drawLine(QPointF(s * 0.28, s * 0.28), QPointF(s * 0.72, s * 0.72))
        p.drawLine(QPointF(s * 0.72, s * 0.28), QPointF(s * 0.28, s * 0.72))

    elif name == "check":
        p.drawLine(QPointF(s * 0.22, s * 0.52), QPointF(s * 0.42, s * 0.72))
        p.drawLine(QPointF(s * 0.42, s * 0.72), QPointF(s * 0.78, s * 0.30))

    elif name == "scan":
        doc = QPainterPath()
        doc.moveTo(s * 0.24, s * 0.14)
        doc.lineTo(s * 0.60, s * 0.14)
        doc.lineTo(s * 0.76, s * 0.30)
        doc.lineTo(s * 0.76, s * 0.86)
        doc.lineTo(s * 0.24, s * 0.86)
        doc.closeSubpath()
        p.drawPath(doc)
        p.drawLine(QPointF(s * 0.60, s * 0.14), QPointF(s * 0.60, s * 0.30))
        p.drawLine(QPointF(s * 0.60, s * 0.30), QPointF(s * 0.76, s * 0.30))
        p.drawLine(QPointF(s * 0.35, s * 0.40), QPointF(s * 0.62, s * 0.40))
        p.drawLine(QPointF(s * 0.35, s * 0.72), QPointF(s * 0.58, s * 0.72))
        p.drawLine(QPointF(s * 0.13, s * 0.56), QPointF(s * 0.87, s * 0.56))

    elif name == "restore":
        p.drawRoundedRect(QRectF(s * 0.15, s * 0.26, s * 0.64, s * 0.56), 2.8, 2.8)
        p.drawEllipse(QPointF(s * 0.33, s * 0.43), s * 0.055, s * 0.055)
        ridge = QPainterPath()
        ridge.moveTo(s * 0.21, s * 0.75)
        ridge.lineTo(s * 0.39, s * 0.56)
        ridge.lineTo(s * 0.52, s * 0.67)
        ridge.lineTo(s * 0.63, s * 0.55)
        ridge.lineTo(s * 0.74, s * 0.75)
        p.drawPath(ridge)
        sx, sy = s * 0.78, s * 0.22
        star = QPainterPath()
        star.moveTo(sx, sy - s * 0.14)
        star.lineTo(sx + s * 0.045, sy - s * 0.045)
        star.lineTo(sx + s * 0.14, sy)
        star.lineTo(sx + s * 0.045, sy + s * 0.045)
        star.lineTo(sx, sy + s * 0.14)
        star.lineTo(sx - s * 0.045, sy + s * 0.045)
        star.lineTo(sx - s * 0.14, sy)
        star.lineTo(sx - s * 0.045, sy - s * 0.045)
        star.closeSubpath()
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(star)

    elif name == "corners":
        arm = s * 0.20
        lo, hi = s * 0.18, s * 0.82
        p.drawLine(QPointF(lo, lo + arm), QPointF(lo, lo))
        p.drawLine(QPointF(lo, lo), QPointF(lo + arm, lo))
        p.drawLine(QPointF(hi - arm, lo), QPointF(hi, lo))
        p.drawLine(QPointF(hi, lo), QPointF(hi, lo + arm))
        p.drawLine(QPointF(hi, hi - arm), QPointF(hi, hi))
        p.drawLine(QPointF(hi, hi), QPointF(hi - arm, hi))
        p.drawLine(QPointF(lo + arm, hi), QPointF(lo, hi))
        p.drawLine(QPointF(lo, hi), QPointF(lo, hi - arm))

    elif name == "mask":
        p.drawEllipse(QPointF(c, c), s * 0.32, s * 0.32)
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        for dx, dy in ((-0.11, -0.10), (0.12, -0.05), (-0.04, 0.12), (0.09, 0.10)):
            p.drawEllipse(QPointF(c + s * dx, c + s * dy), s * 0.045, s * 0.045)

    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------
# Custom Widgets
# ---------------------------------------------------------------------------

class SmoothSliderTrack(QWidget):
    valueChanged = Signal(int)

    def __init__(self, low, high, default=0, parent=None):
        super().__init__(parent)
        self.low = low
        self.high = high
        self.default = default
        self._value = default
        self._hovered = False
        self._dragging = False
        self.setFixedHeight(22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

    def value(self):
        return self._value

    def setValue(self, val, emit=False):
        val = max(self.low, min(self.high, int(round(val))))
        if val != self._value:
            self._value = val
            self.update()
            if emit:
                self.valueChanged.emit(val)

    def _x_to_val(self, x):
        pad = 9
        usable = max(1, self.width() - pad * 2)
        ratio = max(0.0, min(1.0, (x - pad) / usable))
        return self.low + ratio * (self.high - self.low)

    def _val_to_x(self, val):
        pad = 9
        usable = max(1, self.width() - pad * 2)
        ratio = (val - self.low) / float(self.high - self.low)
        return pad + ratio * usable

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.setValue(self._x_to_val(event.position().x()), emit=True)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self.setValue(self._x_to_val(event.position().x()), emit=True)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(self.default, emit=True)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        cy = self.height() / 2.0
        pad = 9
        track_h = 4.0

        # Background track
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2a2f3c"))
        p.drawRoundedRect(QRectF(pad, cy - track_h / 2, self.width() - pad * 2, track_h), 2, 2)

        # Center tick for bipolar sliders
        x_val = self._val_to_x(self._value)
        if self.low < 0 < self.high:
            x_zero = self._val_to_x(0)
            p.setBrush(QColor("#485065"))
            p.drawRect(QRectF(x_zero - 0.75, cy - 6, 1.5, 12))
            left = min(x_zero, x_val)
            width = abs(x_val - x_zero)
        else:
            left = pad
            width = max(0.0, x_val - pad)

        # Filled active bar
        enabled = self.isEnabled()
        if width > 0.5:
            if enabled:
                grad = QLinearGradient(left, cy, left + width, cy)
                grad.setColorAt(0.0, QColor(C_AI_START if self._value < 0 else C_ACCENT))
                grad.setColorAt(1.0, QColor(C_ACCENT_HOVER))
                p.setBrush(grad)
            else:
                p.setBrush(QColor("#3b4152"))
            p.drawRoundedRect(QRectF(left, cy - track_h / 2, width, track_h), 2, 2)

        # Thumb glow when active/hovered
        if enabled and (self._hovered or self._dragging):
            p.setBrush(QColor(79, 140, 255, 58))
            p.drawEllipse(QPointF(x_val, cy), 10.5, 10.5)

        # Thumb knob
        r = 6.8 if (enabled and (self._hovered or self._dragging)) else 5.8
        if enabled:
            p.setBrush(QColor("#ffffff"))
            p.setPen(QPen(QColor(C_ACCENT if self._value != self.default else "#5f6a82"), 1.8))
        else:
            p.setBrush(QColor("#7c8496"))
            p.setPen(QPen(QColor("#3b4152"), 1.6))
        p.drawEllipse(QPointF(x_val, cy), r, r)
        p.end()


class AdjustmentSlider(QWidget):
    valueChanged = Signal(int)

    def __init__(self, label, low, high, default=0, parent=None):
        super().__init__(parent)
        self.default = default
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 6)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.name_label = QLabel(label)
        self.name_label.setStyleSheet(f"color: {C_TEXT_SEC}; font-size: 12px; font-weight: 500;")
        top.addWidget(self.name_label)
        top.addStretch()

        self.track = SmoothSliderTrack(low, high, default)
        self.track.valueChanged.connect(self._on_change)

        self.val_label = QLabel(self._fmt(default))
        self.val_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.val_label.setStyleSheet(
            f"color: {C_TEXT_MUTED}; font-family: 'Consolas', 'Segoe UI'; font-size: 11px; font-weight: 600;"
        )
        self.val_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.val_label.setToolTip("Click to reset")
        self.val_label.mousePressEvent = lambda e: self.reset()
        top.addWidget(self.val_label)
        layout.addLayout(top)

        layout.addWidget(self.track)

    def _fmt(self, val):
        if self.track.low < 0 and val > 0:
            return f"+{val}"
        return str(val)

    def _on_change(self, val):
        self._update_label(val)
        self.valueChanged.emit(val)

    def _update_label(self, val):
        self.val_label.setText(self._fmt(val))
        color = C_ACCENT_HOVER if val != self.default else C_TEXT_MUTED
        self.val_label.setStyleSheet(
            f"color: {color}; font-family: 'Consolas', 'Segoe UI'; font-size: 11px; font-weight: 600;"
        )

    def value(self):
        return self.track.value()

    def setValue(self, val, emit=False):
        self.track.setValue(val, emit=emit)
        self._update_label(self.track.value())

    def reset(self):
        self.setValue(self.default, emit=True)


class ToggleRow(QWidget):
    toggled = Signal(bool)

    def __init__(self, label, checked=True, parent=None):
        super().__init__(parent)
        self._checked = bool(checked)
        self._hovered = False
        self.setFixedHeight(28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        hl = QHBoxLayout(self)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(8)
        self.label = QLabel(label)
        self.label.setStyleSheet(f"color: {C_TEXT_SEC}; font-size: 12px; font-weight: 500; border: none;")
        hl.addWidget(self.label)
        hl.addStretch()
        hl.addSpacing(40)

    def isChecked(self):
        return self._checked

    def setChecked(self, val, emit=False):
        val = bool(val)
        if val != self._checked:
            self._checked = val
            self.update()
            if emit:
                self.toggled.emit(val)

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        color = C_TEXT_SEC if enabled else C_TEXT_MUTED
        self.label.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 500; border: none;")
        self.update()

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setChecked(not self._checked, emit=True)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        tw, th = 36.0, 20.0
        tx = self.width() - tw
        ty = (self.height() - th) / 2.0
        enabled = self.isEnabled()

        if self._checked:
            bg = QColor(C_ACCENT if enabled else "#324360")
        else:
            bg = QColor("#323848" if (enabled and self._hovered) else "#2a2f3c")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(tx, ty, tw, th), th / 2.0, th / 2.0)

        r = 7.0
        kx = tx + tw - th / 2.0 if self._checked else tx + th / 2.0
        ky = ty + th / 2.0
        p.setBrush(QColor("#ffffff" if enabled else "#8d95a5"))
        p.drawEllipse(QPointF(kx, ky), r, r)
        p.end()


class HistogramWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(108)
        self.curves = None  # (b, g, r, lum)
        self.mean_lum = 0.0

    def update_image(self, img):
        if img is None:
            self.curves = None
            self.update()
            return
        small = downscale_max(img, 360)
        b = cv2.calcHist([small], [0], None, [64], [0, 256]).flatten()
        g = cv2.calcHist([small], [1], None, [64], [0, 256]).flatten()
        r = cv2.calcHist([small], [2], None, [64], [0, 256]).flatten()
        gray = to_gray(small)
        lum = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
        self.mean_lum = float(gray.mean())
        peak = max(float(b.max()), float(g.max()), float(r.max()), float(lum.max()), 1.0)
        self.curves = (b / peak, g / peak, r / peak, lum / peak)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        p.setBrush(QColor("#101218"))
        p.setPen(QPen(QColor(C_BORDER), 1))
        p.drawRoundedRect(rect, 10, 10)

        inner = rect.adjusted(10, 24, -10, -10)

        # Header text
        p.setPen(QColor(C_TEXT_MUTED))
        f = QFont("Segoe UI", 8, QFont.Weight.DemiBold)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        p.setFont(f)
        p.drawText(QRectF(12, 6, 120, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "HISTOGRAM")

        if self.curves is not None:
            p.setPen(QColor(C_TEXT_SEC))
            p.setFont(QFont("Consolas", 8))
            p.drawText(
                QRectF(self.width() - 92, 6, 80, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"AVG {int(self.mean_lum)}",
            )

        # Vertical guide lines
        p.setPen(QPen(QColor("#1d212b"), 1))
        for q in (0.25, 0.5, 0.75):
            gx = inner.left() + inner.width() * q
            p.drawLine(QPointF(gx, inner.top()), QPointF(gx, inner.bottom()))

        if self.curves is None:
            p.setPen(QColor(C_TEXT_MUTED))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(inner, Qt.AlignmentFlag.AlignCenter, "Open an image")
            p.end()
            return

        b, g, r, lum = self.curves
        layers = [
            (r, QColor(240, 96, 114, 65), QColor(240, 96, 114, 155)),
            (g, QColor(56, 211, 153, 55), QColor(56, 211, 153, 145)),
            (b, QColor(79, 140, 255, 65), QColor(79, 140, 255, 165)),
            (lum, QColor(237, 240, 245, 22), QColor(237, 240, 245, 160)),
        ]
        n = len(lum)
        for vals, fill, stroke in layers:
            path = QPainterPath()
            path.moveTo(inner.left(), inner.bottom())
            for i, v in enumerate(vals):
                x = inner.left() + (i / (n - 1)) * inner.width()
                y = inner.bottom() - (v ** 0.78) * inner.height()
                path.lineTo(x, y)
            path.lineTo(inner.right(), inner.bottom())
            path.closeSubpath()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawPath(path)

            line_path = QPainterPath()
            for i, v in enumerate(vals):
                x = inner.left() + (i / (n - 1)) * inner.width()
                y = inner.bottom() - (v ** 0.78) * inner.height()
                if i == 0:
                    line_path.moveTo(x, y)
                else:
                    line_path.lineTo(x, y)
            p.setPen(QPen(stroke, 1.25))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(line_path)

        p.end()


class FilterCard(QWidget):
    clicked = Signal()

    def __init__(self, name, subtitle, parent=None):
        super().__init__(parent)
        self.name = name
        self.subtitle = subtitle
        self.thumb = None
        self._hovered = False
        self._pressed = False
        self.setFixedHeight(86)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"{name} — {subtitle}")
        self.setMouseTracking(True)

    def set_thumbnail(self, pixmap):
        self.thumb = pixmap
        self.update()

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self._pressed = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            was_pressed = self._pressed
            self._pressed = False
            self.update()
            if was_pressed and self.rect().contains(event.position().toPoint()):
                self.clicked.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        bg = C_CARD_ACTIVE if self._pressed else (C_CARD_HOVER if self._hovered else C_CARD)
        border = C_ACCENT if self._hovered else C_BORDER
        p.setBrush(QColor(bg))
        p.setPen(QPen(QColor(border), 1.3 if self._hovered else 1.0))
        p.drawRoundedRect(rect, 9, 9)

        thumb_rect = QRectF(5, 5, self.width() - 10, self.height() - 28)
        clip = QPainterPath()
        clip.addRoundedRect(thumb_rect, 6, 6)
        p.save()
        p.setClipPath(clip)
        if self.thumb is not None:
            scaled = self.thumb.scaled(
                int(thumb_rect.width() * 2),
                int(thumb_rect.height() * 2),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            sx = (scaled.width() - thumb_rect.width() * 2) / 2
            sy = (scaled.height() - thumb_rect.height() * 2) / 2
            p.drawPixmap(
                thumb_rect,
                scaled,
                QRectF(sx, sy, thumb_rect.width() * 2, thumb_rect.height() * 2),
            )
        else:
            grad = QLinearGradient(thumb_rect.topLeft(), thumb_rect.bottomRight())
            grad.setColorAt(0.0, QColor("#1b202c"))
            grad.setColorAt(1.0, QColor("#252a38"))
            p.fillRect(thumb_rect, grad)
        p.restore()

        p.setPen(QColor(C_TEXT if self._hovered else C_TEXT_SEC))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        p.drawText(
            QRectF(4, self.height() - 21, self.width() - 8, 17),
            Qt.AlignmentFlag.AlignCenter,
            self.name,
        )
        p.end()


class RailButton(QWidget):
    clicked = Signal()

    def __init__(self, icon_name, label, parent=None):
        super().__init__(parent)
        self.icon_name = icon_name
        self.label = label
        self.active = False
        self._hovered = False
        self.setFixedSize(56, 56)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_active(self, active):
        self.active = active
        self.update()

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(4, 3, self.width() - 8, self.height() - 6)
        if self.active:
            p.setBrush(QColor(C_ACCENT_SOFT))
            p.setPen(QPen(QColor("#2c477a"), 1))
            p.drawRoundedRect(rect, 11, 11)
            # Active side pill
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C_AI_START if self.icon_name == "ai" else C_ACCENT))
            p.drawRoundedRect(QRectF(0, 15, 3, 26), 1.5, 1.5)
        elif self._hovered:
            p.setBrush(QColor(C_CARD))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect, 11, 11)

        if self.active:
            color = "#a78bfa" if self.icon_name == "ai" else C_ACCENT_HOVER
        elif self._hovered:
            color = C_TEXT
        else:
            color = C_TEXT_MUTED

        icon = draw_icon(self.icon_name, color, 20)
        icon.paint(p, QRect((self.width() - 20) // 2, 10, 20, 20))

        p.setPen(QColor(color))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold if self.active else QFont.Weight.Medium))
        p.drawText(QRectF(0, 33, self.width(), 16), Qt.AlignmentFlag.AlignCenter, self.label)
        p.end()


class ReferenceThumb(QWidget):
    removed = Signal(int)

    def __init__(self, index, pixmap, filename, parent=None):
        super().__init__(parent)
        self.index = index
        self.pixmap = pixmap
        self.setFixedSize(64, 64)
        self.setToolTip(f"#{index + 1}: {filename}\nClick × to remove")
        self._hovered = False

    def enterEvent(self, event):
        self._hovered = True
        self.update()

    def leaveEvent(self, event):
        self._hovered = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if pos.x() > self.width() - 22 and pos.y() < 22:
                self.removed.emit(self.index)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 8, 8)
        p.save()
        p.setClipPath(clip)
        scaled = self.pixmap.scaled(
            int(rect.width() * 2),
            int(rect.height() * 2),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        sx = (scaled.width() - rect.width() * 2) / 2
        sy = (scaled.height() - rect.height() * 2) / 2
        p.drawPixmap(rect, scaled, QRectF(sx, sy, rect.width() * 2, rect.height() * 2))
        p.restore()

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(C_ACCENT if self._hovered else C_BORDER_LIGHT), 1.2))
        p.drawRoundedRect(rect, 8, 8)

        # Index badge bottom-left
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(12, 13, 17, 210))
        p.drawRoundedRect(QRectF(5, self.height() - 20, 22, 15), 4, 4)
        p.setPen(QColor(C_TEXT))
        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        p.drawText(QRectF(5, self.height() - 20, 22, 15), Qt.AlignmentFlag.AlignCenter, f"#{self.index + 1}")

        # Remove badge top-right
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(240, 96, 114, 230 if self._hovered else 180))
        p.drawEllipse(QPointF(self.width() - 12, 12), 8, 8)
        p.setPen(QPen(QColor("#ffffff"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(self.width() - 15, 9), QPointF(self.width() - 9, 15))
        p.drawLine(QPointF(self.width() - 9, 9), QPointF(self.width() - 15, 15))
        p.end()


# ---------------------------------------------------------------------------
# Interactive Studio Canvas
# ---------------------------------------------------------------------------

class ImageCanvas(QWidget):
    fileDropped = Signal(str)
    openRequested = Signal()
    aiRequested = Signal()
    zoomChanged = Signal(float)
    compareToggled = Signal(bool)
    quadChanged = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.after_pm = None
        self.before_pm = None
        self._last_before_ref = None
        self.logical_size = None
        self.zoom = 1.0
        self.fit_mode = True
        self.pan = QPointF(0.0, 0.0)
        self.compare_mode = False
        self.split_ratio = 0.5
        self.quad_points = None

        self._panning = False
        self._dragging_split = False
        self._dragging_corner = -1
        self._hover_corner = -1
        self._last_pos = QPointF()
        self._space_held = False
        self._drop_hover = False

        self._build_overlays()

    def _build_overlays(self):
        # Empty state hero card
        self.empty_card = QFrame(self)
        self.empty_card.setObjectName("emptyCard")
        self.empty_card.setFixedSize(410, 290)
        el = QVBoxLayout(self.empty_card)
        el.setContentsMargins(32, 32, 32, 28)
        el.setSpacing(12)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)

        icon_holder = QLabel()
        icon_holder.setFixedSize(62, 62)
        icon_holder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_holder.setPixmap(draw_icon("image", C_ACCENT_HOVER, 30).pixmap(30, 30))
        icon_holder.setStyleSheet(
            "background: #17223a; border: 1px solid #2b4578; border-radius: 18px;"
        )
        el.addWidget(icon_holder, alignment=Qt.AlignmentFlag.AlignCenter)

        title = QLabel("Drop an image to begin")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"color: {C_TEXT}; font-size: 18px; font-weight: 700;")
        el.addWidget(title)

        sub = QLabel("Supports JPG, PNG, BMP, TIFF & WebP\nor generate something new with local Qwen AI")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(f"color: {C_TEXT_SEC}; font-size: 12px;")
        el.addWidget(sub)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_open = QPushButton("Open Image")
        btn_open.setObjectName("primaryBtn")
        btn_open.setIcon(draw_icon("open", "#ffffff", 16))
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.clicked.connect(self.openRequested.emit)

        btn_ai = QPushButton("Qwen AI")
        btn_ai.setObjectName("aiBtn")
        btn_ai.setIcon(draw_icon("ai", "#ffffff", 16))
        btn_ai.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ai.clicked.connect(self.aiRequested.emit)

        btn_row.addWidget(btn_open)
        btn_row.addWidget(btn_ai)
        el.addSpacing(4)
        el.addLayout(btn_row)

        hints = QLabel("Ctrl+O Open   ·   Ctrl+Z Undo   ·   Scroll Zoom   ·   C Compare")
        hints.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hints.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 10px; margin-top: 6px;")
        el.addWidget(hints)

        # Bottom floating zoom/compare pill
        self.hud = QFrame(self)
        self.hud.setObjectName("canvasHud")
        hl = QHBoxLayout(self.hud)
        hl.setContentsMargins(8, 5, 8, 5)
        hl.setSpacing(4)

        self.btn_zoom_out = self._hud_btn("", draw_icon("minus", C_TEXT_SEC, 14), "Zoom out (Ctrl+-)")
        self.btn_zoom_out.clicked.connect(lambda: self.step_zoom(1 / 1.25))
        self.zoom_label = QLabel("100%")
        self.zoom_label.setFixedWidth(48)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setStyleSheet(
            f"color: {C_TEXT}; font-family: 'Consolas'; font-size: 11px; font-weight: 600;"
        )
        self.btn_zoom_in = self._hud_btn("", draw_icon("plus", C_TEXT_SEC, 14), "Zoom in (Ctrl++)")
        self.btn_zoom_in.clicked.connect(lambda: self.step_zoom(1.25))

        sep1 = self._hud_sep()
        self.btn_fit = self._hud_btn("Fit", tooltip="Fit to window (Ctrl+0)")
        self.btn_fit.clicked.connect(self.fit_to_window)
        self.btn_100 = self._hud_btn("1:1", tooltip="Actual size (Ctrl+1)")
        self.btn_100.clicked.connect(self.zoom_actual)

        sep2 = self._hud_sep()
        self.btn_split = self._hud_btn("Split", draw_icon("compare", C_TEXT_SEC, 14), "Before / After split (C)")
        self.btn_split.setCheckable(True)
        self.btn_split.clicked.connect(lambda checked: self.set_compare_mode(checked, emit=True))

        for w in (self.btn_zoom_out, self.zoom_label, self.btn_zoom_in, sep1, self.btn_fit, self.btn_100, sep2, self.btn_split):
            hl.addWidget(w)
        self.hud.adjustSize()
        self.hud.hide()

        # Toast pill
        self.toast = QLabel(self)
        self.toast.setObjectName("toastPill")
        self.toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast.hide()
        self.toast_timer = QTimer(self)
        self.toast_timer.setSingleShot(True)
        self.toast_timer.timeout.connect(self.toast.hide)

        # AI progress overlay card
        self.ai_overlay = QFrame(self)
        self.ai_overlay.setObjectName("aiOverlay")
        self.ai_overlay.setFixedWidth(360)
        al = QVBoxLayout(self.ai_overlay)
        al.setContentsMargins(16, 12, 16, 12)
        al.setSpacing(6)

        row_top = QHBoxLayout()
        ai_dot = QLabel()
        ai_dot.setPixmap(draw_icon("ai", "#a78bfa", 16).pixmap(16, 16))
        self.ai_overlay_title = QLabel("Generating with Qwen AI...")
        self.ai_overlay_title.setStyleSheet(f"color: {C_TEXT}; font-size: 12px; font-weight: 700;")
        self.ai_elapsed_label = QLabel("0:00")
        self.ai_elapsed_label.setStyleSheet(
            f"color: {C_TEXT_SEC}; font-family: 'Consolas'; font-size: 11px;"
        )
        row_top.addWidget(ai_dot)
        row_top.addWidget(self.ai_overlay_title)
        row_top.addStretch()
        row_top.addWidget(self.ai_elapsed_label)
        al.addLayout(row_top)

        self.ai_overlay_status = QLabel("Starting sd-cli...")
        self.ai_overlay_status.setStyleSheet(f"color: {C_TEXT_SEC}; font-size: 11px;")
        al.addWidget(self.ai_overlay_status)

        self.ai_bar = QProgressBar()
        self.ai_bar.setRange(0, 0)
        self.ai_bar.setFixedHeight(4)
        self.ai_bar.setTextVisible(False)
        self.ai_bar.setObjectName("aiProgress")
        al.addWidget(self.ai_bar)
        self.ai_overlay.hide()

    def _hud_btn(self, text, icon=None, tooltip=""):
        b = QPushButton(text)
        b.setObjectName("hudBtn")
        if icon is not None:
            b.setIcon(icon)
        if tooltip:
            b.setToolTip(tooltip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        return b

    def _hud_sep(self):
        s = QFrame()
        s.setFixedSize(1, 16)
        s.setStyleSheet(f"background: {C_BORDER_LIGHT};")
        return s

    def show_toast(self, message, duration=1900):
        self.toast.setText(message)
        self.toast.adjustSize()
        self.toast.resize(self.toast.width() + 26, 32)
        self._position_overlays()
        self.toast.show()
        self.toast.raise_()
        self.toast_timer.start(duration)

    def show_ai_overlay(self, status, elapsed_text="0:00"):
        self.ai_overlay_status.setText(status)
        self.ai_elapsed_label.setText(elapsed_text)
        self._position_overlays()
        self.ai_overlay.show()
        self.ai_overlay.raise_()

    def hide_ai_overlay(self):
        self.ai_overlay.hide()

    def _position_overlays(self):
        cx = self.width() // 2
        cy = self.height() // 2
        self.empty_card.move(cx - self.empty_card.width() // 2, cy - self.empty_card.height() // 2)
        self.hud.adjustSize()
        self.hud.move(cx - self.hud.width() // 2, self.height() - self.hud.height() - 18)
        self.toast.move(cx - self.toast.width() // 2, 18)
        ai_y = self.height() - self.ai_overlay.sizeHint().height() - (68 if self.hud.isVisible() else 24)
        self.ai_overlay.resize(360, max(82, self.ai_overlay.sizeHint().height()))
        self.ai_overlay.move(cx - self.ai_overlay.width() // 2, ai_y)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.after_pm is not None and self.fit_mode:
            self._recalc_fit()
        self._position_overlays()

    def set_images(self, after_img, before_img=None, reset_view=False, logical_size=None):
        if after_img is None:
            self.after_pm = None
            self.before_pm = None
            self._last_before_ref = None
            self.logical_size = None
            self.quad_points = None
            self._dragging_corner = -1
            self._hover_corner = -1
            self.empty_card.show()
            self.hud.hide()
            self.update()
            return
        self.after_pm = bgr_to_pixmap(after_img)
        if logical_size is not None:
            self.logical_size = logical_size
        else:
            self.logical_size = (self.after_pm.width(), self.after_pm.height())
        if before_img is None:
            self.before_pm = self.after_pm
            self._last_before_ref = None
        elif before_img is not self._last_before_ref or reset_view:
            self.before_pm = bgr_to_pixmap(before_img)
            self._last_before_ref = before_img
        self.empty_card.hide()
        self.hud.show()
        if reset_view or self.fit_mode:
            self.fit_mode = True
            self.pan = QPointF(0.0, 0.0)
            self._recalc_fit()
        self._position_overlays()
        self.update()

    def set_compare_mode(self, enabled, emit=False):
        self.compare_mode = bool(enabled)
        self.btn_split.setChecked(self.compare_mode)
        self.update()
        if emit:
            self.compareToggled.emit(self.compare_mode)

    def _recalc_fit(self):
        if self.after_pm is None or self.logical_size is None:
            return
        pad_x, pad_y = 64, 96
        avail_w = max(80, self.width() - pad_x)
        avail_h = max(80, self.height() - pad_y)
        iw, ih = self.logical_size
        self.zoom = min(avail_w / max(1, iw), avail_h / max(1, ih))
        self.pan = QPointF(0.0, -8.0)
        self._sync_zoom_label()

    def _sync_zoom_label(self):
        self.zoom_label.setText(f"{int(round(self.zoom * 100))}%")
        self.zoomChanged.emit(self.zoom)

    def fit_to_window(self):
        if self.after_pm is None:
            return
        self.fit_mode = True
        self._recalc_fit()
        self.update()

    def zoom_actual(self):
        if self.after_pm is None:
            return
        self.fit_mode = False
        self.zoom = 1.0
        self.pan = QPointF(0.0, 0.0)
        self._sync_zoom_label()
        self.update()

    def step_zoom(self, factor, anchor=None):
        if self.after_pm is None:
            return
        old_zoom = self.zoom
        new_zoom = max(0.08, min(8.0, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-4:
            return
        self.fit_mode = False
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        rel = anchor - center - self.pan
        ratio = new_zoom / old_zoom
        self.pan = self.pan - rel * (ratio - 1.0)
        self.zoom = new_zoom
        self._sync_zoom_label()
        self.update()

    def _image_rect(self):
        if self.after_pm is None or self.logical_size is None:
            return QRectF()
        w = self.logical_size[0] * self.zoom
        h = self.logical_size[1] * self.zoom
        cx = self.width() / 2.0 + self.pan.x()
        cy = self.height() / 2.0 + self.pan.y()
        return QRectF(cx - w / 2.0, cy - h / 2.0, w, h)

    def wheelEvent(self, event):
        if self.after_pm is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self.step_zoom(factor, event.position())

    def mouseDoubleClickEvent(self, event):
        if self.after_pm is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if self.fit_mode:
            self.zoom_actual()
        else:
            self.fit_to_window()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            self._panning = False
            self.unsetCursor()
        super().keyReleaseEvent(event)

    def set_quad(self, points):
        if points is None:
            self.quad_points = None
        else:
            self.quad_points = np.asarray(points, dtype=np.float32).reshape(4, 2).copy()
        self._dragging_corner = -1
        self._hover_corner = -1
        self.update()

    def _img_to_canvas(self, pt):
        rect = self._image_rect()
        if self.logical_size is None or rect.isEmpty():
            return QPointF()
        iw, ih = self.logical_size
        return QPointF(
            rect.left() + (float(pt[0]) / max(1.0, float(iw))) * rect.width(),
            rect.top() + (float(pt[1]) / max(1.0, float(ih))) * rect.height(),
        )

    def _canvas_to_img(self, pos):
        rect = self._image_rect()
        if self.logical_size is None or rect.isEmpty():
            return np.array([0.0, 0.0], dtype=np.float32)
        iw, ih = self.logical_size
        nx = (pos.x() - rect.left()) / max(1.0, rect.width())
        ny = (pos.y() - rect.top()) / max(1.0, rect.height())
        px = max(0.0, min(float(iw - 1), nx * float(iw)))
        py = max(0.0, min(float(ih - 1), ny * float(ih)))
        return np.array([px, py], dtype=np.float32)

    def _hit_corner(self, pos, radius=18.0):
        if self.quad_points is None:
            return -1
        best_idx = -1
        best_dist = radius
        for i in range(4):
            cp = self._img_to_canvas(self.quad_points[i])
            dist = float(np.hypot(pos.x() - cp.x(), pos.y() - cp.y()))
            if dist <= best_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    def mousePressEvent(self, event):
        if self.after_pm is None:
            return
        pos = event.position()
        rect = self._image_rect()

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.quad_points is not None
            and not self.compare_mode
            and not self._space_held
        ):
            idx = self._hit_corner(pos)
            if idx >= 0:
                self._dragging_corner = idx
                self._hover_corner = idx
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.update()
                return

        if event.button() == Qt.MouseButton.LeftButton and self.compare_mode and not self._space_held:
            split_x = rect.left() + rect.width() * self.split_ratio
            if abs(pos.x() - split_x) < 20 or rect.contains(pos):
                self._dragging_split = True
                self.split_ratio = max(0.02, min(0.98, (pos.x() - rect.left()) / max(1.0, rect.width())))
                self.update()
                return

        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and (self._space_held or not self.fit_mode)
        ):
            self._panning = True
            self._last_pos = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.after_pm is None:
            return
        pos = event.position()
        if self._dragging_corner >= 0 and self.quad_points is not None:
            self.quad_points[self._dragging_corner] = self._canvas_to_img(pos)
            self.update()
            return
        if self._dragging_split:
            rect = self._image_rect()
            self.split_ratio = max(0.02, min(0.98, (pos.x() - rect.left()) / max(1.0, rect.width())))
            self.update()
            return
        if self._panning:
            self.pan += pos - self._last_pos
            self._last_pos = pos
            self.fit_mode = False
            self.update()
            return
        if self.quad_points is not None and not self.compare_mode and not self._space_held:
            idx = self._hit_corner(pos)
            if idx != self._hover_corner:
                self._hover_corner = idx
                self.update()
            if idx >= 0:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
                return
        if self.compare_mode and not self._space_held:
            rect = self._image_rect()
            split_x = rect.left() + rect.width() * self.split_ratio
            if abs(pos.x() - split_x) < 12 and rect.top() <= pos.y() <= rect.bottom():
                self.setCursor(Qt.CursorShape.SplitHCursor)
                return
        if self._space_held:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, event):
        if self._dragging_corner >= 0:
            self._dragging_corner = -1
            if self.quad_points is not None:
                self.quadChanged.emit(self.quad_points.copy())
            if self._space_held or self._hover_corner >= 0:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            self.update()
            return
        if self._dragging_split:
            self._dragging_split = False
        if self._panning:
            self._panning = False
            if self._space_held:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if os.path.splitext(url.toLocalFile())[1].lower() in IMAGE_EXTS:
                    event.acceptProposedAction()
                    self._drop_hover = True
                    self.update()
                    return
        event.ignore()

    def dragLeaveEvent(self, event):
        self._drop_hover = False
        self.update()

    def dropEvent(self, event: QDropEvent):
        self._drop_hover = False
        self.update()
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.splitext(path)[1].lower() in IMAGE_EXTS:
                self.fileDropped.emit(path)
                break

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Studio backdrop
        grad = QRadialGradient(self.width() * 0.5, self.height() * 0.45, max(self.width(), self.height()) * 0.72)
        grad.setColorAt(0.0, QColor("#151821"))
        grad.setColorAt(1.0, QColor(C_BG))
        p.fillRect(self.rect(), grad)

        # Subtle dot grid
        step = 26
        p.setPen(QColor(255, 255, 255, 11))
        for gx in range(step // 2, self.width(), step):
            for gy in range(step // 2, self.height(), step):
                p.drawPoint(gx, gy)

        if self.after_pm is not None:
            rect = self._image_rect()

            # Layered ambient drop shadow
            p.setPen(Qt.PenStyle.NoPen)
            for pad, alpha in ((18, 30), (10, 45), (4, 65)):
                p.setBrush(QColor(0, 0, 0, alpha))
                p.drawRoundedRect(rect.adjusted(-pad, -pad + 6, pad, pad + 6), 10, 10)

            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom < 2.2)

            if self.compare_mode and self.before_pm is not None:
                split_x = rect.left() + rect.width() * self.split_ratio

                # Right side: After
                p.save()
                p.setClipRect(QRectF(split_x, rect.top(), rect.right() - split_x, rect.height()))
                p.drawPixmap(rect, self.after_pm, QRectF(self.after_pm.rect()))
                p.restore()

                # Left side: Before
                p.save()
                p.setClipRect(QRectF(rect.left(), rect.top(), split_x - rect.left(), rect.height()))
                p.drawPixmap(rect, self.before_pm, QRectF(self.before_pm.rect()))
                p.restore()

                # Subtle border around image
                p.setPen(QPen(QColor("#2c3242"), 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rect)

                # Divider line & handle
                p.setPen(QPen(QColor(0, 0, 0, 140), 4))
                p.drawLine(QPointF(split_x, rect.top()), QPointF(split_x, rect.bottom()))
                p.setPen(QPen(QColor("#ffffff"), 1.6))
                p.drawLine(QPointF(split_x, rect.top()), QPointF(split_x, rect.bottom()))

                hy = rect.center().y()
                p.setBrush(QColor("#141720"))
                p.setPen(QPen(QColor(C_ACCENT_HOVER), 1.8))
                p.drawEllipse(QPointF(split_x, hy), 15, 15)
                p.setPen(QPen(QColor("#ffffff"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.drawLine(QPointF(split_x - 3, hy - 4), QPointF(split_x - 7, hy))
                p.drawLine(QPointF(split_x - 7, hy), QPointF(split_x - 3, hy + 4))
                p.drawLine(QPointF(split_x + 3, hy - 4), QPointF(split_x + 7, hy))
                p.drawLine(QPointF(split_x + 7, hy), QPointF(split_x + 3, hy + 4))

                # Floating BEFORE / AFTER badges
                self._draw_badge(p, rect.left() + 12, rect.top() + 12, "BEFORE")
                self._draw_badge(p, rect.right() - 68, rect.top() + 12, "AFTER", accent=True)
            else:
                p.drawPixmap(rect, self.after_pm, QRectF(self.after_pm.rect()))
                p.setPen(QPen(QColor("#2c3242"), 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rect)

                if self.quad_points is not None:
                    pts = [self._img_to_canvas(self.quad_points[i]) for i in range(4)]
                    poly = QPolygonF(pts)
                    dim_path = QPainterPath()
                    dim_path.setFillRule(Qt.FillRule.OddEvenFill)
                    dim_path.addRect(rect)
                    dim_path.addPolygon(poly)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(0, 0, 0, 115))
                    p.drawPath(dim_path)

                    p.setPen(QPen(QColor(C_ACCENT_HOVER), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPolygon(poly)

                    for i, pt in enumerate(pts):
                        active = (i == self._hover_corner) or (i == self._dragging_corner)
                        r = 8.5 if active else 7.0
                        if active:
                            p.setPen(Qt.PenStyle.NoPen)
                            p.setBrush(QColor(79, 140, 255, 70))
                            p.drawEllipse(pt, 13.0, 13.0)
                        p.setBrush(QColor("#ffffff"))
                        p.setPen(QPen(QColor(C_ACCENT), 2.0))
                        p.drawEllipse(pt, r, r)
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(QColor(C_ACCENT))
                        p.drawEllipse(pt, 2.2, 2.2)

        # Drag-and-drop highlight overlay
        if self._drop_hover:
            p.setBrush(QColor(79, 140, 255, 22))
            p.setPen(QPen(QColor(C_ACCENT_HOVER), 2.5, Qt.PenStyle.DashLine))
            p.drawRoundedRect(self.rect().adjusted(14, 14, -14, -14), 16, 16)
            p.setPen(QColor("#ffffff"))
            p.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Drop image to open")

        p.end()

    def _draw_badge(self, p, x, y, text, accent=False):
        r = QRectF(x, y, 56, 22)
        p.setPen(QPen(QColor(C_ACCENT if accent else "#3a4256"), 1))
        p.setBrush(QColor(18, 24, 38, 215) if accent else QColor(12, 13, 17, 210))
        p.drawRoundedRect(r, 6, 6)
        p.setPen(QColor(C_ACCENT_HOVER if accent else C_TEXT))
        f = QFont("Segoe UI", 7, QFont.Weight.Bold)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        p.setFont(f)
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)


# ---------------------------------------------------------------------------
# Qwen Setup Info Dialog
# ---------------------------------------------------------------------------

class QwenStatusDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Qwen AI Model Status")
        self.setFixedWidth(480)
        self.setStyleSheet(f"background: {C_PANEL}; color: {C_TEXT};")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        ready, items = sd_status_summary()
        title = QLabel("Local Qwen-Image-2.1-Turbo (sd-cli)")
        title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {C_TEXT};")
        layout.addWidget(title)

        sub = QLabel(
            "All required files are detected and ready."
            if ready
            else "Some required files are missing. Check paths or set SD_CLI, SD_MODEL, SD_LLM, SD_VISION, SD_VAE."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {C_SUCCESS if ready else C_WARNING}; font-size: 12px;")
        layout.addWidget(sub)

        for label, path, ok in items:
            card = QFrame()
            card.setStyleSheet(
                f"background: {C_CARD}; border: 1px solid {C_BORDER}; border-radius: 8px;"
            )
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 8, 12, 8)
            cl.setSpacing(2)
            row = QHBoxLayout()
            name_lbl = QLabel(label)
            name_lbl.setStyleSheet("font-size: 12px; font-weight: 600; border: none;")
            state_lbl = QLabel("FOUND" if ok else "MISSING")
            state_lbl.setStyleSheet(
                f"color: {C_SUCCESS if ok else C_DANGER}; font-size: 10px; font-weight: 700; border: none;"
            )
            row.addWidget(name_lbl)
            row.addStretch()
            row.addWidget(state_lbl)
            path_lbl = QLabel(path)
            path_lbl.setWordWrap(True)
            path_lbl.setStyleSheet(f"color: {C_TEXT_MUTED}; font-family: 'Consolas'; font-size: 10px; border: none;")
            cl.addLayout(row)
            cl.addWidget(path_lbl)
            layout.addWidget(card)

        close_btn = QPushButton("Close")
        close_btn.setObjectName("primaryBtn")
        close_btn.clicked.connect(self.accept)
        layout.addSpacing(4)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

def section_label(text):
    lbl = QLabel(text)
    lbl.setObjectName("sectionLabel")
    return lbl


def apply_dark_titlebar(hwnd):
    if sys.platform != "win32":
        return
    try:
        value = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            int(hwnd), 20, ctypes.byref(value), ctypes.sizeof(value)
        )
    except Exception:
        pass


TAB_ADJUST = 0
TAB_FILTERS = 1
TAB_EDIT = 2
TAB_SCAN = 3
TAB_RESTORE = 4
TAB_AI = 5


class PhotoEditorWindow(QMainWindow):
    aiStatusSignal = Signal(str)
    aiFinishedSignal = Signal(object, str)  # (result_img_or_None, error_or_empty)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photo Editor Studio — CSE 281")
        self.setWindowIcon(draw_icon("logo", size=32))
        self.resize(1280, 820)
        self.setMinimumSize(1020, 650)

        self.original = None
        self.image = None
        self.preview_base = None
        self.history = []
        self.redo_stack = []
        self.name = ""
        self.quiet = False
        self.aspect_locked = True
        self.aspect_ratio = 1.0

        self.scan_mode = "bw"
        self.restore_mask_active = False

        self.ai_busy = False
        self.ai_mode = 0  # 0=text2img, 1=edit, 2=multi
        self.ai_start_time = 0.0
        self.ai_cancel_event = threading.Event()
        self.ai_proc_holder = {"proc": None}
        self.multi_refs = []  # list of (path, img)

        self.ai_tick_timer = QTimer(self)
        self.ai_tick_timer.timeout.connect(self._update_ai_timer)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self._render_live_preview)

        self.restore_mask_timer = QTimer(self)
        self.restore_mask_timer.setSingleShot(True)
        self.restore_mask_timer.setInterval(60)
        self.restore_mask_timer.timeout.connect(self._render_restore_mask_preview)

        self.aiStatusSignal.connect(self._on_ai_status)
        self.aiFinishedSignal.connect(self._on_ai_finished)

        self._build_ui()
        self._apply_styles()
        self._bind_shortcuts()
        self._update_action_states()
        self._refresh_ai_badge()
        self._select_tab(0)

    def showEvent(self, event):
        super().showEvent(event)
        apply_dark_titlebar(self.winId())

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("rootWidget")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_topbar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        body.addWidget(self._build_rail())

        self.canvas = ImageCanvas()
        self.canvas.fileDropped.connect(self.load_path)
        self.canvas.openRequested.connect(self.open_image)
        self.canvas.aiRequested.connect(lambda: self._select_tab(TAB_AI))
        self.canvas.compareToggled.connect(self._on_canvas_compare_toggled)
        self.canvas.quadChanged.connect(
            lambda _pts: self.status_left.setText("Manual corners set — click Scan Document")
        )
        body.addWidget(self.canvas, stretch=1)

        body.addWidget(self._build_inspector())
        outer.addLayout(body, stretch=1)

        outer.addWidget(self._build_statusbar())

    def _build_topbar(self):
        bar = QFrame()
        bar.setObjectName("topBar")
        bar.setFixedHeight(54)

        hl = QHBoxLayout(bar)
        hl.setContentsMargins(14, 0, 14, 0)
        hl.setSpacing(8)

        # Brand
        logo = QLabel()
        logo.setPixmap(draw_icon("logo", size=28).pixmap(28, 28))
        hl.addWidget(logo)

        title = QLabel("Photo Editor")
        title.setStyleSheet(f"color: {C_TEXT}; font-size: 14px; font-weight: 700; margin-left: 2px;")
        hl.addWidget(title)

        badge = QLabel("CSE 281")
        badge.setFixedHeight(22)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(
            f"color: {C_ACCENT_HOVER}; background: {C_ACCENT_SOFT}; border: 1px solid #2c477a; "
            "border-radius: 5px; padding: 0px 8px; font-size: 9px; font-weight: 700;"
        )
        hl.addWidget(badge, alignment=Qt.AlignmentFlag.AlignVCenter)

        hl.addStretch()

        # Center file info pill
        self.file_pill = QLabel("No image loaded")
        self.file_pill.setObjectName("filePill")
        self.file_pill.setFixedHeight(28)
        self.file_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl.addWidget(self.file_pill, alignment=Qt.AlignmentFlag.AlignVCenter)

        hl.addStretch()

        # Right toolbar controls
        self.btn_open = QPushButton("Open")
        self.btn_open.setObjectName("toolBtn")
        self.btn_open.setIcon(draw_icon("open", C_TEXT, 16))
        self.btn_open.setToolTip("Open image (Ctrl+O)")
        self.btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open.clicked.connect(self.open_image)
        hl.addWidget(self.btn_open)

        self.btn_undo = QPushButton()
        self.btn_undo.setObjectName("iconBtn")
        self.btn_undo.setIcon(draw_icon("undo", C_TEXT, 16))
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_undo.clicked.connect(self.undo)
        hl.addWidget(self.btn_undo)

        self.btn_redo = QPushButton()
        self.btn_redo.setObjectName("iconBtn")
        self.btn_redo.setIcon(draw_icon("redo", C_TEXT, 16))
        self.btn_redo.setToolTip("Redo (Ctrl+Y)")
        self.btn_redo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_redo.clicked.connect(self.redo)
        hl.addWidget(self.btn_redo)

        self.btn_compare = QPushButton("Compare")
        self.btn_compare.setObjectName("toolBtn")
        self.btn_compare.setIcon(draw_icon("compare", C_TEXT, 16))
        self.btn_compare.setCheckable(True)
        self.btn_compare.setToolTip("Toggle Before / After split view (C)")
        self.btn_compare.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_compare.clicked.connect(self._toggle_compare)
        hl.addWidget(self.btn_compare)

        self.btn_reset_top = QPushButton("Reset")
        self.btn_reset_top.setObjectName("toolBtn")
        self.btn_reset_top.setIcon(draw_icon("reset", C_TEXT_SEC, 16))
        self.btn_reset_top.setToolTip("Revert to original image")
        self.btn_reset_top.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_top.clicked.connect(self.reset_all)
        hl.addWidget(self.btn_reset_top)

        self.btn_export = QPushButton("Export ▾")
        self.btn_export.setObjectName("primaryBtn")
        self.btn_export.setIcon(draw_icon("export", "#ffffff", 15))
        self.btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        export_menu = QMenu(self)
        export_menu.setObjectName("darkMenu")
        a_png = QAction("Save as PNG  (Lossless)   Ctrl+S", self)
        a_png.triggered.connect(lambda: self.save_image("png"))
        a_jpg = QAction("Save as JPG  (Quality 95%)   Ctrl+Shift+S", self)
        a_jpg.triggered.connect(lambda: self.save_image("jpg"))
        a_webp = QAction("Save as WebP  (Compact)", self)
        a_webp.triggered.connect(lambda: self.save_image("webp"))
        export_menu.addAction(a_png)
        export_menu.addAction(a_jpg)
        export_menu.addAction(a_webp)
        self.btn_export.setMenu(export_menu)
        hl.addWidget(self.btn_export)

        return bar

    def _build_rail(self):
        rail = QFrame()
        rail.setObjectName("toolRail")
        rail.setFixedWidth(68)
        vl = QVBoxLayout(rail)
        vl.setContentsMargins(6, 12, 6, 12)
        vl.setSpacing(6)
        vl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.rail_buttons = []
        for idx, (icon_name, label) in enumerate([
            ("adjust", "Adjust"),
            ("filters", "Filters"),
            ("edit", "Edit"),
            ("scan", "Scan"),
            ("restore", "Restore"),
            ("ai", "Qwen AI"),
        ]):
            btn = RailButton(icon_name, label)
            btn.clicked.connect(lambda i=idx: self._select_tab(i))
            vl.addWidget(btn)
            self.rail_buttons.append(btn)

        vl.addStretch()
        return rail

    def _build_inspector(self):
        panel = QFrame()
        panel.setObjectName("inspector")
        panel.setFixedWidth(316)

        vl = QVBoxLayout(panel)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)

        # Panel header
        hdr = QFrame()
        hdr.setFixedHeight(44)
        hdr.setStyleSheet(f"border-bottom: 1px solid {C_BORDER};")
        hh = QHBoxLayout(hdr)
        hh.setContentsMargins(16, 0, 14, 0)
        self.inspector_title = QLabel("Adjustments")
        self.inspector_title.setStyleSheet(f"color: {C_TEXT}; font-size: 13px; font-weight: 700; border: none;")
        hh.addWidget(self.inspector_title)
        hh.addStretch()
        self.inspector_sub = QLabel("LIVE")
        self.inspector_sub.setStyleSheet(
            f"color: {C_TEXT_MUTED}; font-size: 9px; font-weight: 700; letter-spacing: 0.8px; border: none;"
        )
        hh.addWidget(self.inspector_sub)
        vl.addWidget(hdr)

        # Scrollable stack
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setObjectName("inspectorScroll")

        self.stack = QStackedWidget()
        self.stack.setMaximumWidth(312)
        self.stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.stack.addWidget(self._build_adjust_tab())
        self.stack.addWidget(self._build_filters_tab())
        self.stack.addWidget(self._build_edit_tab())
        self.stack.addWidget(self._build_scan_tab())
        self.stack.addWidget(self._build_restore_tab())
        self.stack.addWidget(self._build_ai_tab())
        scroll.setWidget(self.stack)

        vl.addWidget(scroll, stretch=1)
        return panel

    def _make_tab_page(self):
        page = QWidget()
        page.setObjectName("tabPage")
        vl = QVBoxLayout(page)
        vl.setContentsMargins(14, 14, 14, 16)
        vl.setSpacing(10)
        return page, vl

    def _build_adjust_tab(self):
        page, vl = self._make_tab_page()

        self.histogram = HistogramWidget()
        vl.addWidget(self.histogram)

        vl.addSpacing(2)
        vl.addWidget(section_label("TONE & COLOR"))

        card = QFrame()
        card.setObjectName("groupCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 10)
        cl.setSpacing(6)

        self.s_brightness = AdjustmentSlider("Brightness", -100, 100, 0)
        self.s_contrast = AdjustmentSlider("Contrast", -100, 100, 0)
        self.s_saturation = AdjustmentSlider("Saturation", -100, 100, 0)
        self.s_sharpness = AdjustmentSlider("Sharpen", 0, 100, 0)
        self.sliders = [self.s_brightness, self.s_contrast, self.s_saturation, self.s_sharpness]
        for s in self.sliders:
            s.valueChanged.connect(self._on_slider_change)
            cl.addWidget(s)
        vl.addWidget(card)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_reset_sliders = QPushButton("Reset Sliders")
        self.btn_reset_sliders.setObjectName("softBtn")
        self.btn_reset_sliders.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_sliders.clicked.connect(self.reset_sliders_and_preview)

        self.btn_bake = QPushButton("Apply")
        self.btn_bake.setObjectName("primaryBtn")
        self.btn_bake.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_bake.clicked.connect(self.bake_adjustments)
        row.addWidget(self.btn_reset_sliders)
        row.addWidget(self.btn_bake)
        vl.addLayout(row)

        tip = QLabel("Tip: Double-click any slider knob to zero it. Adjustments preview live before applying.")
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; margin-top: 2px;")
        vl.addWidget(tip)

        vl.addStretch()
        return page

    def _build_filters_tab(self):
        page, vl = self._make_tab_page()
        vl.addWidget(section_label("ONE-CLICK FILTERS"))

        grid_wrap = QWidget()
        grid = QGridLayout(grid_wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(7)

        self.filter_cards = []
        for idx, (name, fn, desc) in enumerate(FILTERS):
            card = FilterCard(name, desc)
            card.clicked.connect(lambda f=fn, n=name: self.apply_operation(f, n))
            grid.addWidget(card, idx // 3, idx % 3)
            self.filter_cards.append((card, fn))
        vl.addWidget(grid_wrap)

        hint = QLabel("Click any preview tile to apply it to your photo. Press Ctrl+Z anytime to step back.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; margin-top: 4px;")
        vl.addWidget(hint)

        vl.addStretch()
        return page

    def _build_edit_tab(self):
        page, vl = self._make_tab_page()

        vl.addWidget(section_label("TRANSFORM"))
        tcard = QFrame()
        tcard.setObjectName("groupCard")
        tgrid = QGridLayout(tcard)
        tgrid.setContentsMargins(10, 10, 10, 10)
        tgrid.setSpacing(8)

        transforms = [
            ("Rotate L", "rotate_l", lambda: self.apply_operation(rotate_ccw, "Rotated left")),
            ("Rotate R", "rotate_r", lambda: self.apply_operation(rotate_cw, "Rotated right")),
            ("Flip H", "flip_h", lambda: self.apply_operation(flip_h, "Flipped horizontally")),
            ("Flip V", "flip_v", lambda: self.apply_operation(flip_v, "Flipped vertically")),
        ]
        for i, (label, icon_name, fn) in enumerate(transforms):
            b = QPushButton(label)
            b.setObjectName("softBtn")
            b.setIcon(draw_icon(icon_name, C_TEXT, 16))
            b.setFixedHeight(36)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(fn)
            tgrid.addWidget(b, i // 2, i % 2)
        vl.addWidget(tcard)

        vl.addWidget(section_label("RESIZE"))
        rcard = QFrame()
        rcard.setObjectName("groupCard")
        rl = QVBoxLayout(rcard)
        rl.setContentsMargins(12, 12, 12, 12)
        rl.setSpacing(8)

        dim_row = QHBoxLayout()
        dim_row.setSpacing(6)

        w_box = QVBoxLayout()
        w_box.setSpacing(2)
        w_lbl = QLabel("WIDTH (PX)")
        w_lbl.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 9px; font-weight: 700; border: none;")
        self.spin_w = QSpinBox()
        self.spin_w.setRange(10, 16000)
        self.spin_w.setValue(1024)
        self.spin_w.setObjectName("dimSpin")
        self.spin_w.valueChanged.connect(self._on_width_spin)
        w_box.addWidget(w_lbl)
        w_box.addWidget(self.spin_w)

        self.btn_lock = QPushButton()
        self.btn_lock.setObjectName("lockBtn")
        self.btn_lock.setFixedSize(28, 30)
        self.btn_lock.setCheckable(True)
        self.btn_lock.setChecked(True)
        self.btn_lock.setIcon(draw_icon("lock", C_ACCENT_HOVER, 14))
        self.btn_lock.setToolTip("Lock aspect ratio")
        self.btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lock.clicked.connect(self._toggle_aspect_lock)

        h_box = QVBoxLayout()
        h_box.setSpacing(2)
        h_lbl = QLabel("HEIGHT (PX)")
        h_lbl.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 9px; font-weight: 700; border: none;")
        self.spin_h = QSpinBox()
        self.spin_h.setRange(10, 16000)
        self.spin_h.setValue(1024)
        self.spin_h.setObjectName("dimSpin")
        self.spin_h.valueChanged.connect(self._on_height_spin)
        h_box.addWidget(h_lbl)
        h_box.addWidget(self.spin_h)

        dim_row.addLayout(w_box, stretch=1)
        dim_row.addWidget(self.btn_lock, alignment=Qt.AlignmentFlag.AlignBottom)
        dim_row.addLayout(h_box, stretch=1)
        rl.addLayout(dim_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for pct in (25, 50, 75, 150, 200):
            pb = QPushButton(f"{pct}%")
            pb.setObjectName("chipBtn")
            pb.setCursor(Qt.CursorShape.PointingHandCursor)
            pb.clicked.connect(lambda _=False, p=pct: self._apply_resize_pct(p))
            preset_row.addWidget(pb)
        rl.addLayout(preset_row)

        self.btn_resize = QPushButton("Apply Resize")
        self.btn_resize.setObjectName("primaryBtn")
        self.btn_resize.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_resize.clicked.connect(self.apply_resize)
        rl.addWidget(self.btn_resize)
        vl.addWidget(rcard)

        vl.addWidget(section_label("HISTORY"))
        hrow = QHBoxLayout()
        hrow.setSpacing(8)
        b_undo = QPushButton("Undo")
        b_undo.setObjectName("softBtn")
        b_undo.setIcon(draw_icon("undo", C_TEXT, 14))
        b_undo.setCursor(Qt.CursorShape.PointingHandCursor)
        b_undo.clicked.connect(self.undo)
        b_reset = QPushButton("Reset All")
        b_reset.setObjectName("dangerSoftBtn")
        b_reset.setIcon(draw_icon("reset", C_DANGER, 14))
        b_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        b_reset.clicked.connect(self.reset_all)
        hrow.addWidget(b_undo)
        hrow.addWidget(b_reset)
        vl.addLayout(hrow)

        vl.addStretch()
        return page

    def _make_report_row(self, key_text):
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        k_lbl = QLabel(key_text)
        k_lbl.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; border: none;")
        v_lbl = QLabel("—")
        v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        v_lbl.setStyleSheet(
            f"color: {C_TEXT}; font-family: 'Consolas', 'Segoe UI'; font-size: 11px; font-weight: 600; border: none;"
        )
        row.addWidget(k_lbl)
        row.addStretch()
        row.addWidget(v_lbl)
        return row, v_lbl

    def _build_scan_tab(self):
        page, vl = self._make_tab_page()

        vl.addWidget(section_label("SCAN MODE"))
        seg = QFrame()
        seg.setObjectName("segmented")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(3)

        self.scan_mode_group = QButtonGroup(self)
        self.scan_mode_group.setExclusive(True)
        for idx, label in enumerate(("B&W Scan", "Grayscale", "Color Clean")):
            b = QPushButton(label)
            b.setObjectName("segBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                b.setChecked(True)
            self.scan_mode_group.addButton(b, idx)
            sl.addWidget(b)
        self.scan_mode_group.idClicked.connect(self._set_scan_mode)
        vl.addWidget(seg)

        self.scan_mode_desc = QLabel(
            "Flatten uneven lighting, stretch contrast, and binarize with Otsu plus adaptive ink guard."
        )
        self.scan_mode_desc.setWordWrap(True)
        self.scan_mode_desc.setStyleSheet(f"color: {C_TEXT_SEC}; font-size: 11px;")
        vl.addWidget(self.scan_mode_desc)

        vl.addWidget(section_label("PAGE DETECTION"))
        pcard = QFrame()
        pcard.setObjectName("groupCard")
        pl = QVBoxLayout(pcard)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(8)

        self.t_scan_autocrop = ToggleRow("Auto-detect & warp page", checked=True)
        self.t_scan_autocrop.toggled.connect(self._on_scan_autocrop_toggled)
        pl.addWidget(self.t_scan_autocrop)

        self.s_scan_margin = AdjustmentSlider("White Margin (%)", 0, 10, 3)
        pl.addWidget(self.s_scan_margin)

        self.btn_scan_corners = QPushButton("Preview / Adjust Corners")
        self.btn_scan_corners.setObjectName("softBtn")
        self.btn_scan_corners.setCheckable(True)
        self.btn_scan_corners.setIcon(draw_icon("corners", C_TEXT, 15))
        self.btn_scan_corners.setFixedHeight(34)
        self.btn_scan_corners.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_scan_corners.clicked.connect(self._toggle_scan_corners)
        pl.addWidget(self.btn_scan_corners)
        vl.addWidget(pcard)

        self.btn_scan_run = QPushButton("Scan Document")
        self.btn_scan_run.setObjectName("primaryBtn")
        self.btn_scan_run.setIcon(draw_icon("scan", "#ffffff", 16))
        self.btn_scan_run.setFixedHeight(40)
        self.btn_scan_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_scan_run.clicked.connect(self.run_document_scan)
        vl.addWidget(self.btn_scan_run)

        vl.addWidget(section_label("SCAN REPORT"))
        rcard = QFrame()
        rcard.setObjectName("groupCard")
        rl = QVBoxLayout(rcard)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(6)

        self.scan_report_empty = QLabel(
            "Run Scan Document to flatten shadows, correct perspective, and inspect sharpness & ink ratio."
        )
        self.scan_report_empty.setWordWrap(True)
        self.scan_report_empty.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; border: none;")
        rl.addWidget(self.scan_report_empty)

        self.scan_report_body = QWidget()
        self.scan_report_body.setStyleSheet("background: transparent; border: none;")
        rbl = QVBoxLayout(self.scan_report_body)
        rbl.setContentsMargins(0, 0, 0, 0)
        rbl.setSpacing(6)

        r_sharp, self.lbl_scan_sharp = self._make_report_row("Sharpness")
        r_ink, self.lbl_scan_ink = self._make_report_row("Ink Ratio")
        r_method, self.lbl_scan_method = self._make_report_row("Method")
        r_outline, self.lbl_scan_outline = self._make_report_row("Page Outline")
        r_size, self.lbl_scan_size = self._make_report_row("Output Size")
        for row in (r_sharp, r_ink, r_method, r_outline, r_size):
            rbl.addLayout(row)

        self.btn_scan_compare = QPushButton("Compare Before / After")
        self.btn_scan_compare.setObjectName("softBtn")
        self.btn_scan_compare.setIcon(draw_icon("compare", C_TEXT, 14))
        self.btn_scan_compare.setFixedHeight(32)
        self.btn_scan_compare.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_scan_compare.clicked.connect(self._activate_compare_from_report)
        rbl.addSpacing(4)
        rbl.addWidget(self.btn_scan_compare)

        self.scan_report_body.hide()
        rl.addWidget(self.scan_report_body)
        vl.addWidget(rcard)

        tip = QLabel("Tip: Drag corner handles directly on the canvas to refine tricky page outlines. Press Esc to hide.")
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; margin-top: 2px;")
        vl.addWidget(tip)

        vl.addStretch()
        return page

    def _build_restore_tab(self):
        page, vl = self._make_tab_page()

        vl.addWidget(section_label("DEFECT REMOVAL"))
        dcard = QFrame()
        dcard.setObjectName("groupCard")
        dl = QVBoxLayout(dcard)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(8)

        self.s_restore_thresh = AdjustmentSlider("Defect Threshold", 5, 40, 15)
        self.s_restore_thresh.valueChanged.connect(self._on_restore_thresh_change)
        dl.addWidget(self.s_restore_thresh)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(5)
        for label, val in (("Gentle (24)", 24), ("Standard (15)", 15), ("Strong (10)", 10)):
            cb = QPushButton(label)
            cb.setObjectName("chipBtn")
            cb.setCursor(Qt.CursorShape.PointingHandCursor)
            cb.clicked.connect(lambda _=False, v=val: self.s_restore_thresh.setValue(v, emit=True))
            chip_row.addWidget(cb)
        dl.addLayout(chip_row)

        self.btn_restore_mask = QPushButton("Preview Defect Mask")
        self.btn_restore_mask.setObjectName("softBtn")
        self.btn_restore_mask.setCheckable(True)
        self.btn_restore_mask.setIcon(draw_icon("mask", C_TEXT, 15))
        self.btn_restore_mask.setFixedHeight(34)
        self.btn_restore_mask.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_restore_mask.clicked.connect(self._toggle_restore_mask)
        dl.addWidget(self.btn_restore_mask)

        self.restore_mask_info = QLabel("")
        self.restore_mask_info.setStyleSheet(
            f"color: {C_WARNING}; font-family: 'Consolas', 'Segoe UI'; font-size: 10px; border: none;"
        )
        self.restore_mask_info.hide()
        dl.addWidget(self.restore_mask_info)
        vl.addWidget(dcard)

        vl.addWidget(section_label("TONE & COLOR"))
        tcard = QFrame()
        tcard.setObjectName("groupCard")
        tl = QVBoxLayout(tcard)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setSpacing(6)

        self.s_restore_contrast = AdjustmentSlider("Contrast Lift", 0, 100, 50)
        self.s_restore_sharp = AdjustmentSlider("Detail Sharpen", 0, 100, 40)
        self.t_restore_wb = ToggleRow("Grey-World White Balance", checked=True)
        tl.addWidget(self.s_restore_contrast)
        tl.addWidget(self.s_restore_sharp)
        tl.addWidget(self.t_restore_wb)
        vl.addWidget(tcard)

        action_col = QVBoxLayout()
        action_col.setSpacing(7)
        self.btn_restore_run = QPushButton("Restore Old Photo")
        self.btn_restore_run.setObjectName("primaryBtn")
        self.btn_restore_run.setIcon(draw_icon("restore", "#ffffff", 16))
        self.btn_restore_run.setFixedHeight(40)
        self.btn_restore_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_restore_run.clicked.connect(self.run_old_photo_restore)

        self.btn_restore_reset = QPushButton("Reset Controls")
        self.btn_restore_reset.setObjectName("softBtn")
        self.btn_restore_reset.setFixedHeight(32)
        self.btn_restore_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_restore_reset.clicked.connect(self._reset_restore_controls)
        action_col.addWidget(self.btn_restore_run)
        action_col.addWidget(self.btn_restore_reset)
        vl.addLayout(action_col)

        vl.addWidget(section_label("RESTORATION REPORT"))
        rcard = QFrame()
        rcard.setObjectName("groupCard")
        rl = QVBoxLayout(rcard)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(6)

        self.restore_report_empty = QLabel(
            "Removes grain, dust dots, and scratches via Navier-Stokes inpainting, then lifts LAB contrast."
        )
        self.restore_report_empty.setWordWrap(True)
        self.restore_report_empty.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; border: none;")
        rl.addWidget(self.restore_report_empty)

        self.restore_report_body = QWidget()
        self.restore_report_body.setStyleSheet("background: transparent; border: none;")
        rbl = QVBoxLayout(self.restore_report_body)
        rbl.setContentsMargins(0, 0, 0, 0)
        rbl.setSpacing(6)

        r_areas, self.lbl_restore_areas = self._make_report_row("Scratches Repaired")
        r_cov, self.lbl_restore_cov = self._make_report_row("Pixels Inpainted")
        r_tone, self.lbl_restore_tone = self._make_report_row("Tone Lift")
        r_wb, self.lbl_restore_wb = self._make_report_row("White Balance")
        for row in (r_areas, r_cov, r_tone, r_wb):
            rbl.addLayout(row)

        self.btn_restore_compare = QPushButton("Compare Before / After")
        self.btn_restore_compare.setObjectName("softBtn")
        self.btn_restore_compare.setIcon(draw_icon("compare", C_TEXT, 14))
        self.btn_restore_compare.setFixedHeight(32)
        self.btn_restore_compare.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_restore_compare.clicked.connect(self._activate_compare_from_report)
        rbl.addSpacing(4)
        rbl.addWidget(self.btn_restore_compare)

        self.restore_report_body.hide()
        rl.addWidget(self.restore_report_body)
        vl.addWidget(rcard)

        tip = QLabel("Tip: Preview the coral mask before restoring to avoid erasing fine facial or text details.")
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px; margin-top: 2px;")
        vl.addWidget(tip)

        vl.addStretch()
        return page

    def _build_ai_tab(self):
        page, vl = self._make_tab_page()

        # Readiness badge
        self.ai_status_btn = QPushButton("Checking Qwen setup...")
        self.ai_status_btn.setObjectName("statusPillBtn")
        self.ai_status_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ai_status_btn.clicked.connect(lambda: QwenStatusDialog(self).exec())
        vl.addWidget(self.ai_status_btn)

        vl.addWidget(section_label("MODE"))
        seg = QFrame()
        seg.setObjectName("segmented")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(3, 3, 3, 3)
        sl.setSpacing(3)

        self.ai_mode_group = QButtonGroup(self)
        self.ai_mode_group.setExclusive(True)
        for idx, label in enumerate(("Text → Img", "AI Edit", "Multi-Ref")):
            b = QPushButton(label)
            b.setObjectName("segBtn")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                b.setChecked(True)
            self.ai_mode_group.addButton(b, idx)
            sl.addWidget(b)
        self.ai_mode_group.idClicked.connect(self._set_ai_mode)
        vl.addWidget(seg)

        self.ai_mode_desc = QLabel("Generate a fresh 1024 × 1024 image from your prompt.")
        self.ai_mode_desc.setWordWrap(True)
        self.ai_mode_desc.setStyleSheet(f"color: {C_TEXT_SEC}; font-size: 11px;")
        vl.addWidget(self.ai_mode_desc)

        # Multi-ref container
        self.multi_card = QFrame()
        self.multi_card.setObjectName("groupCard")
        ml = QVBoxLayout(self.multi_card)
        ml.setContentsMargins(10, 10, 10, 10)
        ml.setSpacing(8)

        mh = QHBoxLayout()
        self.multi_count_lbl = QLabel("REFERENCES (0 / 10)")
        self.multi_count_lbl.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 9px; font-weight: 700; border: none;")
        mh.addWidget(self.multi_count_lbl)
        mh.addStretch()
        btn_clear_refs = QPushButton("Clear")
        btn_clear_refs.setObjectName("linkBtn")
        btn_clear_refs.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear_refs.clicked.connect(self._clear_multi_refs)
        mh.addWidget(btn_clear_refs)
        ml.addLayout(mh)

        self.refs_grid = QGridLayout()
        self.refs_grid.setSpacing(6)
        self.refs_grid.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        ml.addLayout(self.refs_grid)

        self.btn_add_refs = QPushButton("Add Reference Images")
        self.btn_add_refs.setObjectName("softBtn")
        self.btn_add_refs.setIcon(draw_icon("plus", C_TEXT, 14))
        self.btn_add_refs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_refs.clicked.connect(self._add_multi_refs)
        ml.addWidget(self.btn_add_refs)
        self.multi_card.hide()
        vl.addWidget(self.multi_card)

        vl.addWidget(section_label("PROMPT"))
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setObjectName("promptBox")
        self.prompt_edit.setFixedHeight(118)
        self.prompt_edit.setPlaceholderText("Describe the image you want Qwen to create...")
        self.prompt_edit.installEventFilter(self)
        vl.addWidget(self.prompt_edit)

        self.btn_generate = QPushButton("Generate with Qwen")
        self.btn_generate.setObjectName("aiBtn")
        self.btn_generate.setIcon(draw_icon("ai", "#ffffff", 16))
        self.btn_generate.setFixedHeight(40)
        self.btn_generate.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_generate.clicked.connect(self.run_ai_job)
        vl.addWidget(self.btn_generate)

        self.btn_cancel_ai = QPushButton("Cancel Generation")
        self.btn_cancel_ai.setObjectName("dangerSoftBtn")
        self.btn_cancel_ai.setFixedHeight(34)
        self.btn_cancel_ai.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel_ai.clicked.connect(self.cancel_ai_job)
        self.btn_cancel_ai.hide()
        vl.addWidget(self.btn_cancel_ai)

        self.ai_note = QLabel("Local Qwen-Image-2.1-Turbo · Ctrl+Enter to run")
        self.ai_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ai_note.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 10px;")
        vl.addWidget(self.ai_note)

        vl.addStretch()
        return page

    def _build_statusbar(self):
        bar = QFrame()
        bar.setObjectName("statusBar")
        bar.setFixedHeight(26)
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(14, 0, 14, 0)
        hl.setSpacing(14)

        self.status_left = QLabel("Ready — open or drop an image to start editing")
        self.status_left.setStyleSheet(f"color: {C_TEXT_MUTED}; font-size: 11px;")
        hl.addWidget(self.status_left)

        hl.addStretch()

        self.status_history = QLabel("History: 0")
        self.status_history.setStyleSheet(f"color: {C_TEXT_MUTED}; font-family: 'Consolas'; font-size: 10px;")
        hl.addWidget(self.status_history)

        self.status_dims = QLabel("—")
        self.status_dims.setStyleSheet(f"color: {C_TEXT_SEC}; font-family: 'Consolas'; font-size: 10px;")
        hl.addWidget(self.status_dims)

        self.status_zoom = QLabel("—")
        self.status_zoom.setStyleSheet(f"color: {C_TEXT_SEC}; font-family: 'Consolas'; font-size: 10px;")
        self.canvas.zoomChanged.connect(lambda z: self.status_zoom.setText(f"{int(round(z * 100))}%"))
        hl.addWidget(self.status_zoom)

        return bar

    def _apply_styles(self):
        self.setStyleSheet(f"""
            QWidget {{
                font-family: 'Segoe UI', system-ui, sans-serif;
                color: {C_TEXT};
            }}
            #rootWidget, #tabPage {{
                background: {C_PANEL};
            }}
            #topBar {{
                background: {C_CHROME};
                border-bottom: 1px solid {C_BORDER};
            }}
            #statusBar {{
                background: {C_CHROME};
                border-top: 1px solid {C_BORDER};
            }}
            #toolRail {{
                background: {C_CHROME};
                border-right: 1px solid {C_BORDER};
            }}
            #inspector {{
                background: {C_PANEL};
                border-left: 1px solid {C_BORDER};
            }}
            #inspectorScroll, #inspectorScroll > QWidget > QWidget {{
                background: {C_PANEL};
            }}
            #filePill {{
                color: {C_TEXT_SEC};
                background: {C_CARD};
                border: 1px solid {C_BORDER};
                border-radius: 7px;
                padding: 4px 12px;
                font-size: 11px;
                font-weight: 500;
            }}
            #sectionLabel {{
                color: {C_TEXT_MUTED};
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.9px;
                padding-top: 4px;
            }}
            #groupCard {{
                background: {C_CARD};
                border: 1px solid {C_BORDER};
                border-radius: 10px;
            }}
            #emptyCard {{
                background: rgba(20, 22, 29, 232);
                border: 1px solid {C_BORDER_LIGHT};
                border-radius: 18px;
            }}
            #canvasHud {{
                background: rgba(18, 20, 26, 228);
                border: 1px solid {C_BORDER_LIGHT};
                border-radius: 12px;
            }}
            #aiOverlay {{
                background: rgba(18, 20, 28, 238);
                border: 1px solid #4c3f8a;
                border-radius: 12px;
            }}
            #toastPill {{
                background: rgba(22, 25, 34, 240);
                color: {C_TEXT};
                border: 1px solid #39425a;
                border-radius: 16px;
                padding: 6px 14px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#primaryBtn {{
                background: {C_ACCENT};
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 7px 14px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#primaryBtn:hover {{
                background: {C_ACCENT_HOVER};
            }}
            QPushButton#primaryBtn:disabled {{
                background: #233048;
                color: #6b768b;
            }}
            QPushButton#primaryBtn::menu-indicator {{
                width: 0px;
            }}
            QPushButton#aiBtn {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {C_AI_START}, stop:1 {C_AI_END});
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 7px 14px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#aiBtn:hover {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8c70ff, stop:1 #639dff);
            }}
            QPushButton#aiBtn:disabled {{
                background: #2a2740;
                color: #777494;
            }}
            QPushButton#toolBtn, QPushButton#softBtn {{
                background: {C_CARD};
                color: {C_TEXT};
                border: 1px solid {C_BORDER};
                border-radius: 8px;
                padding: 6px 11px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton#toolBtn:hover, QPushButton#softBtn:hover {{
                background: {C_CARD_HOVER};
                border-color: {C_BORDER_LIGHT};
            }}
            QPushButton#toolBtn:checked, QPushButton#softBtn:checked {{
                background: {C_ACCENT_SOFT};
                border-color: {C_ACCENT};
                color: {C_ACCENT_HOVER};
            }}
            QPushButton#toolBtn:disabled, QPushButton#softBtn:disabled {{
                color: {C_TEXT_MUTED};
                background: #171a21;
                border-color: #20232d;
            }}
            QPushButton#iconBtn {{
                background: {C_CARD};
                border: 1px solid {C_BORDER};
                border-radius: 8px;
                padding: 6px;
                min-width: 30px;
                max-width: 30px;
                min-height: 30px;
                max-height: 30px;
            }}
            QPushButton#iconBtn:hover {{
                background: {C_CARD_HOVER};
                border-color: {C_BORDER_LIGHT};
            }}
            QPushButton#iconBtn:disabled {{
                background: #171a21;
                border-color: #1e212a;
            }}
            QPushButton#dangerSoftBtn {{
                background: #27181d;
                color: {C_DANGER};
                border: 1px solid #452630;
                border-radius: 8px;
                padding: 6px 11px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton#dangerSoftBtn:hover {{
                background: #361f26;
                border-color: {C_DANGER};
            }}
            QPushButton#hudBtn {{
                background: transparent;
                color: {C_TEXT_SEC};
                border: none;
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#hudBtn:hover {{
                background: {C_CARD_HOVER};
                color: {C_TEXT};
            }}
            QPushButton#hudBtn:checked {{
                background: {C_ACCENT_SOFT};
                color: {C_ACCENT_HOVER};
            }}
            QPushButton#chipBtn {{
                background: #14171e;
                color: {C_TEXT_SEC};
                border: 1px solid {C_BORDER};
                border-radius: 6px;
                padding: 4px 0px;
                font-size: 10px;
                font-weight: 600;
            }}
            QPushButton#chipBtn:hover {{
                background: {C_CARD_HOVER};
                color: {C_TEXT};
                border-color: {C_ACCENT};
            }}
            QPushButton#lockBtn {{
                background: #14171e;
                border: 1px solid {C_BORDER};
                border-radius: 7px;
            }}
            QPushButton#lockBtn:checked {{
                background: {C_ACCENT_SOFT};
                border: 1px solid #2c477a;
            }}
            QPushButton#statusPillBtn {{
                background: {C_CARD};
                color: {C_TEXT_SEC};
                border: 1px solid {C_BORDER};
                border-radius: 8px;
                padding: 7px 10px;
                font-size: 11px;
                font-weight: 600;
                text-align: left;
            }}
            QPushButton#statusPillBtn:hover {{
                border-color: {C_BORDER_LIGHT};
                background: {C_CARD_HOVER};
            }}
            QPushButton#linkBtn {{
                background: transparent;
                color: {C_TEXT_SEC};
                border: none;
                font-size: 10px;
                font-weight: 600;
            }}
            QPushButton#linkBtn:hover {{
                color: {C_DANGER};
            }}
            #segmented {{
                background: #101218;
                border: 1px solid {C_BORDER};
                border-radius: 9px;
            }}
            QPushButton#segBtn {{
                background: transparent;
                color: {C_TEXT_MUTED};
                border: none;
                border-radius: 6px;
                padding: 6px 4px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#segBtn:hover {{
                color: {C_TEXT};
            }}
            QPushButton#segBtn:checked {{
                background: {C_CARD_HOVER};
                color: {C_TEXT};
            }}
            QSpinBox#dimSpin {{
                background: #12141b;
                color: {C_TEXT};
                border: 1px solid {C_BORDER};
                border-radius: 7px;
                padding: 5px 8px;
                font-family: 'Consolas', monospace;
                font-size: 12px;
            }}
            QSpinBox#dimSpin:focus {{
                border-color: {C_ACCENT};
            }}
            QSpinBox#dimSpin::up-button, QSpinBox#dimSpin::down-button {{
                width: 0px;
                border: none;
            }}
            QPlainTextEdit#promptBox {{
                background: #11131a;
                color: {C_TEXT};
                border: 1px solid {C_BORDER};
                border-radius: 10px;
                padding: 10px;
                font-size: 12px;
                selection-background-color: {C_ACCENT};
            }}
            QPlainTextEdit#promptBox:focus {{
                border-color: {C_AI_START};
            }}
            QProgressBar#aiProgress {{
                background: #1e2230;
                border: none;
                border-radius: 2px;
            }}
            QProgressBar#aiProgress::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {C_AI_START}, stop:1 {C_AI_END});
                border-radius: 2px;
            }}
            QMenu#darkMenu {{
                background: {C_CARD};
                color: {C_TEXT};
                border: 1px solid {C_BORDER_LIGHT};
                border-radius: 8px;
                padding: 5px;
            }}
            QMenu#darkMenu::item {{
                padding: 7px 14px;
                border-radius: 5px;
                font-size: 12px;
            }}
            QMenu#darkMenu::item:selected {{
                background: {C_ACCENT};
                color: #ffffff;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 7px;
                margin: 2px;
            }}
            QScrollBar::handle:vertical {{
                background: #2b3040;
                border-radius: 3px;
                min-height: 28px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: #3d455a;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
        """)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_image)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=lambda: self.save_image("png"))
        QShortcut(QKeySequence("Ctrl+Shift+S"), self, activated=lambda: self.save_image("jpg"))
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+0"), self, activated=self.canvas.fit_to_window)
        QShortcut(QKeySequence("Ctrl+1"), self, activated=self.canvas.zoom_actual)
        QShortcut(QKeySequence("Ctrl++"), self, activated=lambda: self.canvas.step_zoom(1.25))
        QShortcut(QKeySequence("Ctrl+="), self, activated=lambda: self.canvas.step_zoom(1.25))
        QShortcut(QKeySequence("Ctrl+-"), self, activated=lambda: self.canvas.step_zoom(1 / 1.25))
        QShortcut(QKeySequence("C"), self, activated=self._hotkey_compare)
        QShortcut(QKeySequence("Escape"), self, activated=self._hotkey_escape)

    def eventFilter(self, obj, event):
        if obj is self.prompt_edit and event.type() == QEvent.Type.KeyPress:
            if (
                event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            ):
                self.run_ai_job()
                return True
        return super().eventFilter(obj, event)

    def _hotkey_compare(self):
        if self.focusWidget() is self.prompt_edit or self.image is None:
            return
        self.btn_compare.setChecked(not self.btn_compare.isChecked())
        self._toggle_compare(self.btn_compare.isChecked())

    def _hotkey_escape(self):
        if self.canvas.quad_points is not None:
            self._clear_scan_corners()
            self.status_left.setText("Corner overlay closed")
        elif self.restore_mask_active:
            self._clear_restore_mask_preview(restore_canvas=True)
            self.status_left.setText("Defect mask preview closed")

    # -----------------------------------------------------------------------
    # Navigation & State Helpers
    # -----------------------------------------------------------------------

    def _select_tab(self, index):
        if index != TAB_SCAN:
            self._clear_scan_corners()
        if index != TAB_RESTORE and self.restore_mask_active:
            self._clear_restore_mask_preview(restore_canvas=True)
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.rail_buttons):
            btn.set_active(i == index)
        titles = [
            ("Adjustments", "LIVE"),
            ("Filters", "9 PRESETS"),
            ("Transform & Size", "EDIT"),
            ("Document Scan", "SCANNER"),
            ("Old Photo Restore", "RESTORE"),
            ("Qwen AI Studio", "LOCAL"),
        ]
        title, sub = titles[index]
        self.inspector_title.setText(title)
        self.inspector_sub.setText(sub)

    def _set_ai_mode(self, mode):
        self.ai_mode = mode
        if mode == 0:
            self.ai_mode_desc.setText("Generate a fresh 1024 × 1024 image from your prompt.")
            self.prompt_edit.setPlaceholderText("Describe the image you want Qwen to create...")
            self.multi_card.hide()
            self.btn_generate.setText("Generate Image")
        elif mode == 1:
            self.ai_mode_desc.setText("Edit the currently open image using a text instruction.")
            self.prompt_edit.setPlaceholderText("What should change in the image?")
            self.multi_card.hide()
            self.btn_generate.setText("Apply AI Edit")
        else:
            self.ai_mode_desc.setText("Build a new scene from up to 10 reference images. #1 sets size.")
            self.prompt_edit.setPlaceholderText("Describe what Qwen should build from these references...")
            self.multi_card.show()
            self.btn_generate.setText("Generate from Refs")

    def _refresh_ai_badge(self):
        ready, items = sd_status_summary()
        if ready:
            self.ai_status_btn.setText("●  Qwen-Image-2.1-Turbo Ready")
            self.ai_status_btn.setStyleSheet(
                f"background: #12211c; color: {C_SUCCESS}; border: 1px solid #224b3c; "
                "border-radius: 8px; padding: 7px 10px; font-size: 11px; font-weight: 600; text-align: left;"
            )
        else:
            missing = sum(1 for _, _, ok in items if not ok)
            self.ai_status_btn.setText(f"●  Setup needed ({missing} file{'s' if missing != 1 else ''} missing)")
            self.ai_status_btn.setStyleSheet(
                f"background: #241e12; color: {C_WARNING}; border: 1px solid #4d3d1f; "
                "border-radius: 8px; padding: 7px 10px; font-size: 11px; font-weight: 600; text-align: left;"
            )

    def _has_slider_changes(self):
        return any(s.value() != s.default for s in self.sliders)

    def _update_action_states(self):
        has_img = self.image is not None
        self.btn_export.setEnabled(has_img)
        self.btn_compare.setEnabled(has_img)
        self.btn_reset_top.setEnabled(has_img)
        self.btn_undo.setEnabled(bool(self.history))
        self.btn_redo.setEnabled(bool(self.redo_stack))
        self.btn_bake.setEnabled(has_img and self._has_slider_changes())
        self.btn_reset_sliders.setEnabled(self._has_slider_changes())
        self.btn_resize.setEnabled(has_img)
        self.btn_scan_run.setEnabled(has_img)
        self.btn_scan_corners.setEnabled(has_img and self.t_scan_autocrop.isChecked())
        self.btn_scan_compare.setEnabled(has_img)
        self.btn_restore_run.setEnabled(has_img)
        self.btn_restore_mask.setEnabled(has_img)
        self.btn_restore_compare.setEnabled(has_img)
        self.status_history.setText(f"History: {len(self.history)}")

        if has_img:
            h, w = self.image.shape[:2]
            dirty = " •" if (self.history or self._has_slider_changes()) else ""
            self.file_pill.setText(f"{self.name}{dirty}   ·   {w} × {h} px")
            self.status_dims.setText(f"{w} × {h}")
        else:
            self.file_pill.setText("No image loaded")
            self.status_dims.setText("—")
            self.status_zoom.setText("—")

    def _sync_resize_spins(self):
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        self.aspect_ratio = w / float(max(1, h))
        self.quiet = True
        self.spin_w.setValue(w)
        self.spin_h.setValue(h)
        self.quiet = False

    def _push_history(self):
        if self.image is None:
            return
        self.history.append(self.image.copy())
        if len(self.history) > MAX_HISTORY:
            self.history.pop(0)
        self.redo_stack.clear()

    def _refresh_filter_thumbnails(self):
        if self.image is None:
            for card, _ in self.filter_cards:
                card.set_thumbnail(None)
            return
        tiny = downscale_max(self.image, 160)
        for card, fn in self.filter_cards:
            try:
                out = fn(tiny)
                card.set_thumbnail(bgr_to_pixmap(out))
            except Exception:
                card.set_thumbnail(None)

    def _current_adjusted(self, source=None):
        base = self.image if source is None else source
        return adjust(
            base,
            self.s_brightness.value(),
            (self.s_contrast.value() + 100) / 100.0,
            (self.s_saturation.value() + 100) / 100.0,
            self.s_sharpness.value() / 100.0,
        )

    def _set_active_image(self, img, reset_view=False, refresh_thumbs=True):
        self.image = img
        self.preview_base = downscale_max(img, 1600) if img is not None else None
        self._sync_resize_spins()
        if refresh_thumbs:
            self._refresh_filter_thumbnails()
        if img is None:
            self.canvas.set_images(None)
            self.histogram.update_image(None)
        else:
            self.canvas.set_images(img, self.original, reset_view=reset_view)
            self.histogram.update_image(self.preview_base)
        self._update_action_states()

    # -----------------------------------------------------------------------
    # File Operations
    # -----------------------------------------------------------------------

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", IMAGE_FILTER)
        if path:
            self.load_path(path)

    def load_path(self, path):
        img = read_image(path)
        if img is None:
            self.canvas.show_toast("Could not open that file", 2400)
            self.status_left.setText("Failed to open image")
            return
        self.original = img.copy()
        self.history = []
        self.redo_stack = []
        self.name = os.path.basename(path)
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self._reset_scan_report()
        self._reset_restore_report()
        self._reset_slider_values()
        self.btn_compare.setChecked(False)
        self.canvas.set_compare_mode(False)
        self._set_active_image(img.copy(), reset_view=True)
        self.status_left.setText(f"Opened {self.name}")
        self.canvas.show_toast(f"Opened {self.name}")

    def save_image(self, ext):
        if self.image is None:
            return
        base_name = os.path.splitext(self.name)[0] or "edited"
        filter_map = {
            "png": "PNG Image (*.png)",
            "jpg": "JPEG Image (*.jpg *.jpeg)",
            "webp": "WebP Image (*.webp)",
        }
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export as {ext.upper()}",
            f"{base_name}.{ext}",
            filter_map.get(ext, f"{ext.upper()} (*.{ext})"),
        )
        if not path:
            return
        try:
            write_image(path, self._current_adjusted())
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
            return
        fname = os.path.basename(path)
        self.status_left.setText(f"Saved {fname}")
        self.canvas.show_toast(f"Saved {fname}")

    # -----------------------------------------------------------------------
    # Live Adjustments, Filters & Transforms
    # -----------------------------------------------------------------------

    def _reset_slider_values(self):
        self.quiet = True
        for s in self.sliders:
            s.setValue(s.default, emit=False)
        self.quiet = False

    def _on_slider_change(self, _value):
        if self.quiet or self.image is None:
            self._update_action_states()
            return
        self._update_action_states()
        self.preview_timer.start()

    def _render_live_preview(self):
        if self.image is None:
            return
        adjusted_preview = self._current_adjusted(self.preview_base)
        h, w = self.image.shape[:2]
        self.canvas.set_images(
            adjusted_preview,
            self.original,
            reset_view=False,
            logical_size=(w, h),
        )
        self.histogram.update_image(adjusted_preview)

    def reset_sliders_and_preview(self):
        self._reset_slider_values()
        if self.image is not None:
            self.canvas.set_images(self.image, self.original, reset_view=False)
            self.histogram.update_image(self.preview_base)
            self.canvas.show_toast("Sliders reset")
        self._update_action_states()

    def _refresh_canvas_display(self):
        if self.image is None:
            self.canvas.set_images(None)
            self.histogram.update_image(None)
            return
        if self._has_slider_changes():
            adjusted_preview = self._current_adjusted(self.preview_base)
            h, w = self.image.shape[:2]
            self.canvas.set_images(
                adjusted_preview,
                self.original,
                reset_view=False,
                logical_size=(w, h),
            )
            self.histogram.update_image(adjusted_preview)
        else:
            self.canvas.set_images(self.image, self.original, reset_view=False)
            self.histogram.update_image(self.preview_base)

    def bake_adjustments(self):
        if self.image is None or not self._has_slider_changes():
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self._push_history()
        baked = self._current_adjusted(self.image)
        self._reset_slider_values()
        self._set_active_image(baked, reset_view=False)
        self.status_left.setText("Adjustments applied")
        self.canvas.show_toast("Applied adjustments")

    def apply_operation(self, func, label):
        if self.image is None:
            self.canvas.show_toast("Open an image first", 1600)
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self._push_history()
        result = func(self._current_adjusted(self.image))
        self._reset_slider_values()
        self._set_active_image(result, reset_view=False)
        self.status_left.setText(f"Applied {label}")
        self.canvas.show_toast(label)

    def undo(self):
        if not self.history:
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self.redo_stack.append(self.image.copy())
        img = self.history.pop()
        self._reset_slider_values()
        self._set_active_image(img, reset_view=False)
        self.status_left.setText("Undid last change")
        self.canvas.show_toast("Undid change")

    def redo(self):
        if not self.redo_stack:
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self.history.append(self.image.copy())
        img = self.redo_stack.pop()
        self._reset_slider_values()
        self._set_active_image(img, reset_view=False)
        self.status_left.setText("Redid change")
        self.canvas.show_toast("Redid change")

    def reset_all(self):
        if self.original is None:
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self._push_history()
        self._reset_slider_values()
        self._set_active_image(self.original.copy(), reset_view=True)
        self.status_left.setText("Reset to original image")
        self.canvas.show_toast("Reset to original")

    def _toggle_compare(self, checked):
        if checked:
            self._clear_scan_corners()
            if self.restore_mask_active:
                self._clear_restore_mask_preview(restore_canvas=True)
        self.canvas.set_compare_mode(checked)
        self.status_left.setText("Before / After comparison active — drag divider" if checked else "Ready")

    def _on_canvas_compare_toggled(self, checked):
        self.btn_compare.setChecked(checked)
        if checked:
            self._clear_scan_corners()
            if self.restore_mask_active:
                self._clear_restore_mask_preview(restore_canvas=True)
        self.status_left.setText("Before / After comparison active — drag divider" if checked else "Ready")

    def _activate_compare_from_report(self):
        if self.image is None:
            return
        self.btn_compare.setChecked(True)
        self._toggle_compare(True)

    # -----------------------------------------------------------------------
    # Document Scan Controls
    # -----------------------------------------------------------------------

    def _set_scan_mode(self, mode_id):
        modes = [
            (
                "bw",
                "Flatten uneven lighting, stretch contrast, and binarize with Otsu plus adaptive ink guard.",
            ),
            (
                "gray",
                "Remove shadows and uneven lighting, returning a clean contrast-stretched grayscale page.",
            ),
            (
                "color",
                "Preserve ink, stamps, and highlights while flattening page shadows across colour channels.",
            ),
        ]
        self.scan_mode, desc = modes[mode_id]
        self.scan_mode_desc.setText(desc)

    def _on_scan_autocrop_toggled(self, enabled):
        self.s_scan_margin.setEnabled(enabled)
        if not enabled:
            self._clear_scan_corners()
        self._update_action_states()

    def _clear_scan_corners(self):
        self.canvas.set_quad(None)
        if hasattr(self, "btn_scan_corners"):
            self.btn_scan_corners.setChecked(False)

    def _reset_scan_report(self):
        self.scan_report_empty.show()
        self.scan_report_body.hide()

    def _toggle_scan_corners(self, checked):
        if not checked:
            self._clear_scan_corners()
            self.status_left.setText("Corner overlay closed")
            return
        if self.image is None:
            self.btn_scan_corners.setChecked(False)
            self.canvas.show_toast("Open an image first", 1600)
            return
        if self.btn_compare.isChecked():
            self.btn_compare.setChecked(False)
            self.canvas.set_compare_mode(False)

        source = self._current_adjusted(self.image)
        corners, found = page_corners(source, margin=self.s_scan_margin.value() / 100.0)
        if found:
            self.canvas.set_quad(corners)
            self.status_left.setText("Drag corner handles to adjust page outline")
            self.canvas.show_toast("Drag corners to fine-tune page outline", 2200)
        else:
            h, w = source.shape[:2]
            fallback = np.array(
                [
                    [w * 0.08, h * 0.08],
                    [w * 0.92, h * 0.08],
                    [w * 0.92, h * 0.92],
                    [w * 0.08, h * 0.92],
                ],
                dtype=np.float32,
            )
            self.canvas.set_quad(fallback)
            self.status_left.setText("No crisp outline found — adjust corners manually")
            self.canvas.show_toast("No crisp outline — drag corners manually", 2400)

    def run_document_scan(self):
        if self.image is None:
            self.canvas.show_toast("Open an image first", 1600)
            return
        custom_corners = self.canvas.quad_points.copy() if self.canvas.quad_points is not None else None
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        prev_shape = self.image.shape[:2]

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            source = self._current_adjusted(self.image)
            result, report = document_enhance(
                source,
                auto_crop=self.t_scan_autocrop.isChecked(),
                mode=self.scan_mode,
                margin=self.s_scan_margin.value() / 100.0,
                custom_corners=custom_corners,
            )
        finally:
            QApplication.restoreOverrideCursor()

        self._push_history()
        self._reset_slider_values()
        self._set_active_image(result, reset_view=(result.shape[:2] != prev_shape))

        verdict = report["sharpness_verdict"]
        v_color = C_SUCCESS if verdict == "Sharp" else C_WARNING
        self.lbl_scan_sharp.setText(f"{verdict} ({report['laplacian_var']:.0f})")
        self.lbl_scan_sharp.setStyleSheet(
            f"color: {v_color}; font-family: 'Consolas', 'Segoe UI'; font-size: 11px; font-weight: 600; border: none;"
        )
        self.lbl_scan_ink.setText(f"{report['ink_ratio'] * 100.0:.1f}%")
        self.lbl_scan_method.setText(report["method"])
        self.lbl_scan_outline.setText(report["outline_status"])
        ow, oh = report["output_size"]
        self.lbl_scan_size.setText(f"{ow} × {oh} px")
        self.scan_report_empty.hide()
        self.scan_report_body.show()

        self.status_left.setText(
            f"Document scanned · {verdict} ({report['method']}, ink {report['ink_ratio'] * 100.0:.1f}%)"
        )
        self.canvas.show_toast(f"Document scanned · {verdict} ({report['method']})", 2300)

    # -----------------------------------------------------------------------
    # Old Photo Restoration Controls
    # -----------------------------------------------------------------------

    def _reset_restore_report(self):
        self.restore_report_empty.show()
        self.restore_report_body.hide()

    def _reset_restore_controls(self):
        self.s_restore_thresh.setValue(15, emit=True)
        self.s_restore_contrast.setValue(50, emit=False)
        self.s_restore_sharp.setValue(40, emit=False)
        self.t_restore_wb.setChecked(True, emit=False)
        self.canvas.show_toast("Restoration controls reset", 1600)

    def _on_restore_thresh_change(self, _value):
        if self.restore_mask_active and self.image is not None:
            self.restore_mask_timer.start()

    def _toggle_restore_mask(self, checked):
        if not checked:
            self._clear_restore_mask_preview(restore_canvas=True)
            self.status_left.setText("Defect mask preview closed")
            return
        if self.image is None:
            self.btn_restore_mask.setChecked(False)
            self.canvas.show_toast("Open an image first", 1600)
            return
        if self.btn_compare.isChecked():
            self.btn_compare.setChecked(False)
            self.canvas.set_compare_mode(False)
        self.restore_mask_active = True
        self._render_restore_mask_preview()

    def _clear_restore_mask_preview(self, restore_canvas=True):
        was_active = self.restore_mask_active
        self.restore_mask_active = False
        if hasattr(self, "restore_mask_timer"):
            self.restore_mask_timer.stop()
        if hasattr(self, "btn_restore_mask"):
            self.btn_restore_mask.setChecked(False)
        if hasattr(self, "restore_mask_info"):
            self.restore_mask_info.hide()
            self.restore_mask_info.setText("")
        if was_active and restore_canvas:
            self._refresh_canvas_display()

    def _render_restore_mask_preview(self):
        if not self.restore_mask_active or self.image is None:
            return
        if self.btn_compare.isChecked():
            self.btn_compare.setChecked(False)
            self.canvas.set_compare_mode(False)

        base = self._current_adjusted(self.preview_base)
        settled = cv2.medianBlur(base, 3)
        mask = scratch_mask(settled, threshold=self.s_restore_thresh.value(), ksize=7)
        areas = scratch_count(mask)
        pct = float(np.mean(mask > 0)) * 100.0

        overlay = base.copy()
        hit = mask > 0
        if np.any(hit):
            tint = np.array([90.0, 80.0, 245.0], dtype=np.float32)
            overlay[hit] = np.clip(
                overlay[hit].astype(np.float32) * 0.35 + tint * 0.65, 0, 255
            ).astype(np.uint8)

        h, w = self.image.shape[:2]
        self.canvas.set_images(overlay, self.original, reset_view=False, logical_size=(w, h))
        msg = f"Mask preview: {areas} areas ({pct:.2f}%)"
        self.restore_mask_info.setText(msg)
        self.restore_mask_info.show()
        self.status_left.setText(msg)

    def run_old_photo_restore(self):
        if self.image is None:
            self.canvas.show_toast("Open an image first", 1600)
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)

        threshold = self.s_restore_thresh.value()
        contrast_strength = self.s_restore_contrast.value()
        sharp_strength = self.s_restore_sharp.value()
        wb = self.t_restore_wb.isChecked()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            source = self._current_adjusted(self.image)
            result, report = old_photo_restore(
                source,
                threshold=threshold,
                contrast_strength=contrast_strength,
                sharp_strength=sharp_strength,
                white_balance=wb,
            )
        finally:
            QApplication.restoreOverrideCursor()

        self._push_history()
        self._reset_slider_values()
        self._set_active_image(result, reset_view=False)

        areas = report["scratches_repaired"]
        self.lbl_restore_areas.setText(
            f"{areas} areas" if areas > 0 else "0 areas (clean photo)"
        )
        self.lbl_restore_cov.setText(f"{report['mask_coverage'] * 100.0:.2f}%")
        steps = []
        if contrast_strength > 0:
            steps.append(f"CLAHE {contrast_strength}%")
        if sharp_strength > 0:
            steps.append(f"Sharp {sharp_strength}%")
        self.lbl_restore_tone.setText(" + ".join(steps) if steps else "Original L")
        wb_text = "Grey-World Applied" if wb else "Original Preserved"
        self.lbl_restore_wb.setText(wb_text)
        self.lbl_restore_wb.setStyleSheet(
            f"color: {C_SUCCESS if wb else C_TEXT_SEC}; font-family: 'Consolas', 'Segoe UI'; font-size: 11px; font-weight: 600; border: none;"
        )
        self.restore_report_empty.hide()
        self.restore_report_body.show()

        self.status_left.setText(
            f"Photo restored · {areas} scratch areas repaired ({report['mask_coverage'] * 100.0:.2f}%)"
        )
        self.canvas.show_toast(f"Photo restored · {areas} areas repaired", 2300)

    # -----------------------------------------------------------------------
    # Resize Controls
    # -----------------------------------------------------------------------

    def _toggle_aspect_lock(self, checked):
        self.aspect_locked = checked
        self.btn_lock.setIcon(draw_icon("lock" if checked else "unlock", C_ACCENT_HOVER if checked else C_TEXT_MUTED, 14))

    def _on_width_spin(self, val):
        if self.quiet or not self.aspect_locked or self.image is None:
            return
        self.quiet = True
        self.spin_h.setValue(max(10, int(round(val / self.aspect_ratio))))
        self.quiet = False

    def _on_height_spin(self, val):
        if self.quiet or not self.aspect_locked or self.image is None:
            return
        self.quiet = True
        self.spin_w.setValue(max(10, int(round(val * self.aspect_ratio))))
        self.quiet = False

    def _apply_resize_pct(self, pct):
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        self.quiet = True
        self.spin_w.setValue(max(10, int(round(w * pct / 100.0))))
        self.spin_h.setValue(max(10, int(round(h * pct / 100.0))))
        self.quiet = False

    def apply_resize(self):
        if self.image is None:
            return
        w, h = self.spin_w.value(), self.spin_h.value()
        if w < 10 or h < 10:
            return
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        self._push_history()
        base = self._current_adjusted(self.image)
        interp = cv2.INTER_AREA if (w < base.shape[1] and h < base.shape[0]) else cv2.INTER_CUBIC
        resized = cv2.resize(base, (w, h), interpolation=interp)
        self._reset_slider_values()
        self._set_active_image(resized, reset_view=False)
        self.status_left.setText(f"Resized to {w} × {h} px")
        self.canvas.show_toast(f"Resized {w} × {h}")

    # -----------------------------------------------------------------------
    # Qwen AI Studio
    # -----------------------------------------------------------------------

    def _add_multi_refs(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select Reference Images", "", IMAGE_FILTER)
        if not paths:
            return
        for path in paths:
            if len(self.multi_refs) >= 10:
                break
            img = read_image(path)
            if img is not None:
                self.multi_refs.append((path, img))
        self._rebuild_refs_grid()

    def _remove_multi_ref(self, idx):
        if 0 <= idx < len(self.multi_refs):
            self.multi_refs.pop(idx)
            self._rebuild_refs_grid()

    def _clear_multi_refs(self):
        self.multi_refs.clear()
        self._rebuild_refs_grid()

    def _rebuild_refs_grid(self):
        while self.refs_grid.count():
            item = self.refs_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for i, (path, img) in enumerate(self.multi_refs):
            pm = bgr_to_pixmap(downscale_max(img, 140))
            thumb = ReferenceThumb(i, pm, os.path.basename(path))
            thumb.removed.connect(self._remove_multi_ref)
            self.refs_grid.addWidget(thumb, i // 3, i % 3)
        self.multi_count_lbl.setText(f"REFERENCES ({len(self.multi_refs)} / 10)")

    def run_ai_job(self):
        if self.ai_busy:
            return
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            self.canvas.show_toast("Enter a prompt first", 1800)
            self.prompt_edit.setFocus()
            return
        try:
            sd_check()
        except RuntimeError as error:
            QMessageBox.critical(self, "Qwen Setup", str(error))
            self._refresh_ai_badge()
            return

        if self.ai_mode == 0:
            images, width, height = [], 1024, 1024
            note = "Generating 1024 × 1024 from text..."
        elif self.ai_mode == 1:
            if self.image is None:
                self.canvas.show_toast("Open an image first for AI Edit", 2000)
                return
            base = self._current_adjusted(self.image)
            width, height = sd_size(base)
            images = [base]
            note = f"Editing image · {width} × {height}"
        else:
            if not self.multi_refs:
                self.canvas.show_toast("Add at least 1 reference image", 2000)
                return
            images = [img for _, img in self.multi_refs]
            width, height = sd_size(images[0])
            note = f"Building from {len(images)} references · {width} × {height}"

        self.ai_busy = True
        self.ai_cancel_event.clear()
        self.ai_start_time = time.time()
        self.btn_generate.setEnabled(False)
        self.btn_cancel_ai.show()
        self.ai_note.setText("Running locally on sd-cli...")
        self.status_left.setText(note)
        self.canvas.show_ai_overlay(note, "0:00")
        self.ai_tick_timer.start(500)

        def worker():
            try:
                result = sd_generate(
                    prompt,
                    images,
                    width,
                    height,
                    lambda msg: self.aiStatusSignal.emit(msg),
                    cancel_event=self.ai_cancel_event,
                    proc_holder=self.ai_proc_holder,
                )
            except Exception as err:
                self.aiFinishedSignal.emit(None, str(err))
                return
            self.aiFinishedSignal.emit(result, "")

        threading.Thread(target=worker, daemon=True).start()

    def cancel_ai_job(self):
        if not self.ai_busy:
            return
        self.ai_cancel_event.set()
        proc = self.ai_proc_holder.get("proc")
        if proc is not None:
            try:
                proc.terminate()
            except OSError:
                pass
        self.canvas.show_ai_overlay("Cancelling...", self._elapsed_str())

    def _elapsed_str(self):
        secs = max(0, int(time.time() - self.ai_start_time))
        return f"{secs // 60}:{secs % 60:02d}"

    def _update_ai_timer(self):
        if self.ai_busy:
            self.canvas.ai_elapsed_label.setText(self._elapsed_str())

    def _on_ai_status(self, message):
        self.status_left.setText(message)
        self.canvas.ai_overlay_status.setText(message)

    def _on_ai_finished(self, result, error):
        self.ai_busy = False
        self.ai_tick_timer.stop()
        self.btn_generate.setEnabled(True)
        self.btn_cancel_ai.hide()
        self.canvas.hide_ai_overlay()
        self.ai_note.setText("Local Qwen-Image-2.1-Turbo · Ctrl+Enter to run")

        if error == "__CANCELLED__":
            self.status_left.setText("AI generation cancelled")
            self.canvas.show_toast("Generation cancelled")
            return
        if error:
            self.status_left.setText("Qwen AI stopped with an error")
            QMessageBox.critical(self, "Qwen AI Error", error)
            return

        w, h = result.shape[1], result.shape[0]
        self._clear_scan_corners()
        self._clear_restore_mask_preview(restore_canvas=False)
        if self.image is None:
            self.original = result.copy()
            self.history = []
            self.redo_stack = []
            self.name = "qwen.png"
            self._reset_scan_report()
            self._reset_restore_report()
            self._reset_slider_values()
            self._set_active_image(result.copy(), reset_view=True)
        else:
            self._push_history()
            self._reset_slider_values()
            self._set_active_image(result.copy(), reset_view=False)
        self.status_left.setText(f"Qwen AI done · {w} × {h} px")
        self.canvas.show_toast(f"Generated {w} × {h}")


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PhotoEditorWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
