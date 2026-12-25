# -*- coding: utf-8 -*-
"""
Tự động khử nhiễu, khử mờ (CLAHE dịu), phóng to 2x Lanczos cho ảnh < 1000px
và tăng độ sắc nét biên (Unsharp Mask) tự nhiên cho toàn bộ ảnh trong assets/images/.
Hỗ trợ đường dẫn Unicode tiếng Việt an toàn trên Windows.
"""

import json
import os
import subprocess
import sys


def ensure_packages():
    required = [
        ("PIL", "pillow"),
        ("cv2", "opencv-python-headless"),
        ("numpy", "numpy"),
    ]
    missing = []
    for mod_name, pip_name in required:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"[INFO] Đang cài đặt thư viện còn thiếu: {', '.join(missing)} ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_packages()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageFilter, ImageOps  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(SCRIPT_DIR, "assets", "images")
ORIG_DIR = os.path.join(SCRIPT_DIR, "_work", "originals")
MANIFEST_PATH = os.path.join(SCRIPT_DIR, "_work", "image_manifest.json")

VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def read_image_unicode(path):
    raw = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        pil_img = Image.open(path)
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        arr = np.array(pil_img)
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return img


def enhance_single_image(src_path, dst_path):
    bgr = read_image_unicode(src_path)
    orig_h, orig_w = bgr.shape[:2]

    if orig_h > orig_w * 1.08:
        orientation = "portrait"
    elif orig_w > orig_h * 1.08:
        orientation = "landscape"
    else:
        orientation = "square"

    below_hd = bool(max(orig_w, orig_h) < 1280 or min(orig_w, orig_h) < 900)

    # 1. Khử nhiễu hạt nhẹ, giữ tự nhiên làn da
    if max(orig_w, orig_h) <= 1800:
        denoised = cv2.fastNlMeansDenoisingColored(
            bgr, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=21
        )
    else:
        denoised = cv2.bilateralFilter(bgr, d=5, sigmaColor=20, sigmaSpace=20)

    # 2. Cân bằng tương phản cục bộ dịu (CLAHE trên kênh L của hệ màu LAB)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    l_out = cv2.addWeighted(l_clahe, 0.65, l_chan, 0.35, 0)
    balanced_bgr = cv2.cvtColor(cv2.merge((l_out, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # 3. Nâng độ phân giải 2x bằng Lanczos + làm mịn viền nhẹ nếu chiều rộng < 1000px
    upscaled = False
    if orig_w < 1000:
        rgb_tmp = cv2.cvtColor(balanced_bgr, cv2.COLOR_BGR2RGB)
        pil_tmp = Image.fromarray(rgb_tmp)
        new_size = (orig_w * 2, orig_h * 2)
        pil_up = pil_tmp.resize(new_size, Image.Resampling.LANCZOS)
        bgr_up = cv2.cvtColor(np.array(pil_up), cv2.COLOR_RGB2BGR)
        balanced_bgr = cv2.bilateralFilter(bgr_up, d=5, sigmaColor=16, sigmaSpace=16)
        upscaled = True

    # 4. Tăng độ sắc nét biên vừa phải (Unsharp Mask)
    rgb_final = cv2.cvtColor(balanced_bgr, cv2.COLOR_BGR2RGB)
    pil_final = Image.fromarray(rgb_final)
    pil_final = pil_final.filter(ImageFilter.UnsharpMask(radius=1.4, percent=115, threshold=3))

    final_w, final_h = pil_final.size

    # 5. Lưu JPEG tối ưu cho web
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    pil_final.save(
        dst_path,
        format="JPEG",
        quality=92,
        optimize=True,
        progressive=True,
        subsampling=0,
    )
    size_kb = round(os.path.getsize(dst_path) / 1024, 1)

    return {
        "filename": os.path.basename(dst_path),
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "final_w": int(final_w),
        "final_h": int(final_h),
        "orientation": orientation,
        "upscaled": upscaled,
        "below_hd": below_hd,
        "size_kb": size_kb,
    }


def main():
    use_originals = os.path.isdir(ORIG_DIR) and any(
        f.lower().endswith(VALID_EXTS) for f in os.listdir(ORIG_DIR)
    )
    src_dir = ORIG_DIR if use_originals else IMAGES_DIR

    if not os.path.isdir(src_dir):
        print(f"[ERROR] Không tìm thấy thư mục ảnh: {src_dir}")
        sys.exit(1)

    files = sorted(
        f for f in os.listdir(src_dir)
        if f.lower().endswith(VALID_EXTS) and os.path.isfile(os.path.join(src_dir, f))
    )

    if not files:
        print(f"[WARN] Chưa có ảnh nào trong {src_dir}")
        sys.exit(0)

    print(f"[ENHANCE] Nguồn ảnh: {src_dir} -> Đích: {IMAGES_DIR} ({len(files)} ảnh)", flush=True)
    print(f"{'Filename':<22} {'Orig':<13} {'Final':<13} {'Upscaled':<10} {'BelowHD':<9} {'Size(KB)':>9}")
    print("-" * 80)

    manifest = []
    for fname in files:
        stem, _ = os.path.splitext(fname)
        out_name = f"{stem}.jpg"
        src_path = os.path.join(src_dir, fname)
        dst_path = os.path.join(IMAGES_DIR, out_name)
        info = enhance_single_image(src_path, dst_path)
        manifest.append(info)
        print(
            f"{info['filename']:<22} "
            f"{info['orig_w']}x{info['orig_h']:<7} "
            f"{info['final_w']}x{info['final_h']:<7} "
            f"{str(info['upscaled']):<10} "
            f"{str(info['below_hd']):<9} "
            f"{info['size_kb']:>9.1f}"
        )

    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("-" * 80)
    print(f"[DONE] Đã xử lý {len(manifest)} ảnh và lưu manifest tại: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
