"""Text detection (EasyOCR), recognition (VietOCR) and reading order."""
import cv2
import numpy as np
from PIL import Image

EASY_OCR_PARAMS = {"canvas_size": 3200, "mag_ratio": 1.5, "min_size": 10}
PAD = 5
MIN_BOX_HEIGHT = 12     # drop boxes this low before recognition
TIE_RATIO = 0.10        # area difference treated as a tie
NEAR_K = 1.0            # "near anchor": gap <= NEAR_K * anchor height
MIN_ANCHOR_ALPHA = 3    # anchor needs more than this many letters
SEP = " | "
USE_BATCH = False


def configure(cfg):
    global PAD, MIN_BOX_HEIGHT, TIE_RATIO, NEAR_K, MIN_ANCHOR_ALPHA, SEP, USE_BATCH
    EASY_OCR_PARAMS.update({k: cfg[k] for k in EASY_OCR_PARAMS})
    PAD, MIN_BOX_HEIGHT = cfg["pad"], cfg["min_box_height"]
    TIE_RATIO, NEAR_K = cfg["tie_ratio"], cfg["near_k"]
    MIN_ANCHOR_ALPHA, SEP, USE_BATCH = cfg["min_anchor_alpha"], cfg["separator"], cfg["use_batch"]

# =========================================================
# 4. CHUYỂN OUTPUT DETECT THÀNH POLYGON
# =========================================================

def detect_boxes(reader, img_rgb, params=None):

    if params is None:
        params = EASY_OCR_PARAMS

    horizontal_list, free_list = reader.detect(
        img_rgb,
        canvas_size=params["canvas_size"],
        mag_ratio=params["mag_ratio"],
        min_size=params["min_size"]
    )

    # Detect trả về danh sách theo từng ảnh
    horizontal = horizontal_list[0] if horizontal_list else []
    free = free_list[0] if free_list else []

    boxes = []

    # -----------------------------------------
    # Horizontal boxes:
    # [x_min, x_max, y_min, y_max]
    # -----------------------------------------

    for box in horizontal:

        x_min, x_max, y_min, y_max = map(float, box)

        polygon = np.array([
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max]
        ], dtype=np.float32)

        boxes.append(polygon)

    # -----------------------------------------
    # Free-form boxes:
    # polygon gồm các điểm tọa độ
    # -----------------------------------------

    for box in free:

        polygon = np.asarray(
            box,
            dtype=np.float32
        ).reshape(-1, 2)

        if len(polygon) >= 3:
            boxes.append(polygon)

    return boxes

def get_box_info(polygon, image_shape):

    H, W = image_shape[:2]

    xs = polygon[:, 0]
    ys = polygon[:, 1]

    x_min = max(0, int(np.floor(xs.min())))
    x_max = min(W, int(np.ceil(xs.max())))

    y_min = max(0, int(np.floor(ys.min())))
    y_max = min(H, int(np.ceil(ys.max())))

    width = max(0, x_max - x_min)
    height = max(0, y_max - y_min)

    area = width * height

    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "width": width,
        "height": height,
        "area": area,
        "center_x": (x_min + x_max) / 2,
        "center_y": (y_min + y_max) / 2
    }


# =========================================================
# 7. CROP BOX VỚI PADDING
# =========================================================

def crop_box(img_rgb, info, pad=None):
    pad = PAD if pad is None else pad

    H, W = img_rgb.shape[:2]

    x_min = max(0, info["x_min"] - pad)
    x_max = min(W, info["x_max"] + pad)

    y_min = max(0, info["y_min"] - pad)
    y_max = min(H, info["y_max"] + pad)

    crop = img_rgb[
        y_min:y_max,
        x_min:x_max
    ]

    return crop

def box_gap(box_a, box_b):

    dx = max(
        0,
        box_a["x_min"] - box_b["x_max"],
        box_b["x_min"] - box_a["x_max"]
    )

    dy = max(
        0,
        box_a["y_min"] - box_b["y_max"],
        box_b["y_min"] - box_a["y_max"]
    )

    return np.sqrt(dx ** 2 + dy ** 2)


# =========================================================
# 9. SẮP XẾP BOX THEO THỨ TỰ ĐỌC
# =========================================================

def sort_boxes_reading_order(boxes):

    if not boxes:
        return []

    # Sắp xếp sơ bộ theo tọa độ y
    sorted_boxes = sorted(
        boxes,
        key=lambda b: b["center_y"]
    )

    rows = []

    for box in sorted_boxes:

        assigned = False

        for row in rows:

            row_center = np.mean([
                b["center_y"] for b in row
            ])

            row_height = np.median([
                b["height"] for b in row
            ])

            threshold = max(
                1,
                row_height * 0.5
            )

            if abs(
                box["center_y"] - row_center
            ) <= threshold:

                row.append(box)
                assigned = True
                break

        if not assigned:
            rows.append([box])

    # Sắp xếp các box trong cùng một dòng từ trái sang phải
    ordered = []

    for row in rows:

        row = sorted(
            row,
            key=lambda b: b["center_x"]
        )

        ordered.extend(row)

    return ordered

def is_anchor_eligible(text):
    return sum(ch.isalpha() for ch in text) > MIN_ANCHOR_ALPHA


def recognize(vietocr, pil_imgs):
    if not pil_imgs:
        return []
    if USE_BATCH:
        try:
            res = [t.strip() for t in vietocr.predict_batch(pil_imgs)]
            if len(res) == len(pil_imgs):
                return res
        except Exception:
            pass
    out = []
    for im in pil_imgs:
        try:
            out.append(vietocr.predict(im).strip())
        except Exception:
            out.append("")
    return out


def order_boxes(boxes, anchor):
    by_area = sorted(boxes, key=lambda b: -b["area"])

    # nhóm hòa: so với box liền trước trong thứ tự diện tích giảm dần
    groups = [[by_area[0]]]
    for prev, cur in zip(by_area, by_area[1:]):
        if abs(prev["area"] - cur["area"]) <= TIE_RATIO * prev["area"]:
            groups[-1].append(cur)
        else:
            groups.append([cur])

    near_thr = NEAR_K * max(anchor["height"], 1)
    ordered = []
    for gid, g in enumerate(groups):
        near = [b for b in g
                if b["box_id"] == anchor["box_id"] or box_gap(b, anchor) <= near_thr]
        near_ids = {b["box_id"] for b in near}
        far = [b for b in g if b["box_id"] not in near_ids]
        for b in near:
            b["group_id"], b["near_anchor"] = gid, True
        for b in far:
            b["group_id"], b["near_anchor"] = gid, False
        # trong mỗi nhóm: trên -> dưới, trái -> phải
        ordered += sort_boxes_reading_order(near) + sort_boxes_reading_order(far)
    return ordered


def extract_cover_text(image_path, reader, vietocr, params=None):
    params = params or EASY_OCR_PARAMS
    empty = {"text": "", "boxes": [], "n_detected": 0, "n_dropped": 0, "status": ""}

    try:    # cv2.imread cannot open non-ASCII paths on Windows
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        img = None
    if img is None:
        return {**empty, "status": "no_image"}
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    polygons = detect_boxes(reader, img_rgb, params)
    cands, n_dropped = [], 0
    for box_id, poly in enumerate(polygons):
        info = get_box_info(poly, img_rgb.shape)
        if info["area"] <= 0 or info["height"] <= MIN_BOX_HEIGHT:
            n_dropped += 1
            continue
        crop = crop_box(img_rgb, info, pad=PAD)
        if crop.size == 0:
            n_dropped += 1
            continue
        info["box_id"] = box_id
        info["_img"] = Image.fromarray(crop)
        cands.append(info)

    texts = recognize(vietocr, [c["_img"] for c in cands])
    for c, t in zip(cands, texts):
        c["text"] = t
        del c["_img"]
    cands = [c for c in cands if c["text"]]

    if not cands:
        return {**empty, "n_detected": len(polygons), "n_dropped": n_dropped, "status": "no_text"}

    eligible = [c for c in cands if is_anchor_eligible(c["text"])]
    anchor = max(eligible or cands, key=lambda b: b["area"])
    ordered = order_boxes(cands, anchor)
    for i, b in enumerate(ordered):
        b["order"] = i
        b["is_anchor"] = b["box_id"] == anchor["box_id"]

    return {"text": SEP.join(b["text"] for b in ordered), "boxes": ordered,
            "n_detected": len(polygons), "n_dropped": n_dropped, "status": "ok"}
