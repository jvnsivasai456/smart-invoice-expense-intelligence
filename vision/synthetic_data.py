"""Deterministic synthetic receipt image and ground-truth label generator.

Generates realistic receipt images across all five expense categories
(food, travel, office, utilities, other) with varied visual conditions
(straight, rotated/tilted, perspective-warped on dark backgrounds, and noisy/
unevenly lit) for OpenCV, OCR, NLP, and ML evaluation.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in (None, ""):
    _ROOT_DIR = str(Path(__file__).resolve().parent.parent)
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)

from config import IMAGES_DIR, LABELS_DIR, get_logger
from vision.preprocess import save_image

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SyntheticReceiptSpec:
    """Blueprint for generating one synthetic receipt image and ground-truth label."""

    receipt_id: str
    vendor: str
    category: str
    invoice_number: str
    iso_date: str
    display_date: str
    items: tuple[tuple[str, int, float], ...]
    tax_rate: float
    condition: str  # 'clean', 'tilted', 'perspective', 'noisy_shadow'
    angle_deg: float = 0.0
    seed: int = 42


DEFAULT_RECEIPT_SPECS: tuple[SyntheticReceiptSpec, ...] = (
    SyntheticReceiptSpec(
        receipt_id="receipt_01",
        vendor="STARBUCKS COFFEE",
        category="food",
        invoice_number="INV-1001",
        iso_date="2026-10-02",
        display_date="2026-10-02",
        items=(("Caffe Latte", 2, 5.25), ("Butter Croissant", 1, 3.75)),
        tax_rate=0.08,
        condition="perspective",
        angle_deg=8.0,
        seed=101,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_02",
        vendor="UBER TRIP",
        category="travel",
        invoice_number="UB-2044",
        iso_date="2026-10-04",
        display_date="10/04/2026",
        items=(("Airport Ride SFO", 1, 48.50), ("Booking Fee", 1, 2.50)),
        tax_rate=0.05,
        condition="tilted",
        angle_deg=-11.0,
        seed=102,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_03",
        vendor="STAPLES OFFICE",
        category="office",
        invoice_number="ST-3309",
        iso_date="2026-10-06",
        display_date="2026-10-06",
        items=(("Copy Paper Ream", 3, 9.50), ("Gel Pens 12pk", 2, 11.25), ("Binder Clips", 1, 4.50)),
        tax_rate=0.085,
        condition="noisy_shadow",
        angle_deg=0.0,
        seed=103,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_04",
        vendor="PG&E ELECTRIC",
        category="utilities",
        invoice_number="PGE-8812",
        iso_date="2026-10-08",
        display_date="Oct 08, 2026",
        items=(("Monthly Electric Usage", 1, 132.40), ("Grid Service Fee", 1, 14.60)),
        tax_rate=0.06,
        condition="tilted",
        angle_deg=12.5,
        seed=104,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_05",
        vendor="FEDEX OFFICE",
        category="other",
        invoice_number="FX-5190",
        iso_date="2026-10-10",
        display_date="2026-10-10",
        items=(("Express Parcel", 1, 26.80), ("Packing Box", 2, 4.10)),
        tax_rate=0.08,
        condition="perspective",
        angle_deg=-7.5,
        seed=105,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_06",
        vendor="BLUE BOTTLE COFFEE",
        category="food",
        invoice_number="BB-1104",
        iso_date="2026-10-12",
        display_date="10/12/2026",
        items=(("Pour Over Coffee", 2, 6.00), ("Almond Tart", 1, 5.50)),
        tax_rate=0.08,
        condition="scanned_tilted",
        angle_deg=6.5,
        seed=106,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_07",
        vendor="CHIPOTLE GRILL",
        category="food",
        invoice_number="CH-4418",
        iso_date="2026-10-14",
        display_date="2026-10-14",
        items=(("Chicken Bowl", 2, 11.40), ("Chips & Guac", 1, 4.95)),
        tax_rate=0.085,
        condition="tilted",
        angle_deg=9.0,
        seed=107,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_08",
        vendor="WHOLE FOODS MARKET",
        category="food",
        invoice_number="WF-7721",
        iso_date="2026-10-15",
        display_date="2026-10-15",
        items=(("Organic Apples", 2, 4.50), ("Sparkling Water", 1, 6.99), ("Sourdough Loaf", 1, 5.49)),
        tax_rate=0.04,
        condition="perspective",
        angle_deg=6.0,
        seed=108,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_09",
        vendor="DELTA AIR LINES",
        category="travel",
        invoice_number="DL-9910",
        iso_date="2026-10-17",
        display_date="Oct 17, 2026",
        items=(("Flight SFO-LAX", 1, 245.00), ("Checked Bag", 1, 35.00)),
        tax_rate=0.075,
        condition="noisy_shadow",
        angle_deg=0.0,
        seed=109,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_10",
        vendor="MARRIOTT HOTEL",
        category="travel",
        invoice_number="MH-6021",
        iso_date="2026-10-19",
        display_date="2026-10-19",
        items=(("Standard Room Night", 2, 189.00), ("Parking Valet", 2, 28.00)),
        tax_rate=0.12,
        condition="perspective",
        angle_deg=-9.0,
        seed=110,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_11",
        vendor="AMTRAK RAIL",
        category="travel",
        invoice_number="AM-3120",
        iso_date="2026-10-21",
        display_date="10/21/2026",
        items=(("Coach Ticket", 1, 64.00), ("Quiet Car Seat", 1, 8.00)),
        tax_rate=0.05,
        condition="tilted",
        angle_deg=-6.5,
        seed=111,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_12",
        vendor="OFFICE DEPOT",
        category="office",
        invoice_number="OD-4820",
        iso_date="2026-10-23",
        display_date="2026-10-23",
        items=(("Laser Toner Cartridge", 1, 79.99), ("Sticky Notes Pack", 2, 7.50)),
        tax_rate=0.085,
        condition="tilted",
        angle_deg=10.5,
        seed=112,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_13",
        vendor="AMAZON BUSINESS",
        category="office",
        invoice_number="AB-5519",
        iso_date="2026-10-25",
        display_date="2026-10-25",
        items=(("USB-C Hub", 1, 34.95), ("Wireless Mouse", 1, 29.95)),
        tax_rate=0.08,
        condition="clean",
        angle_deg=0.0,
        seed=113,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_14",
        vendor="ADOBE SYSTEMS",
        category="office",
        invoice_number="AD-7102",
        iso_date="2026-10-27",
        display_date="Oct 27, 2026",
        items=(("Creative Cloud Plan", 1, 59.99), ("Stock Assets Addon", 1, 19.99)),
        tax_rate=0.0,
        condition="noisy_shadow",
        angle_deg=0.0,
        seed=114,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_15",
        vendor="COMCAST INTERNET",
        category="utilities",
        invoice_number="CM-2291",
        iso_date="2026-10-29",
        display_date="2026-10-29",
        items=(("Business Fiber 500", 1, 89.99), ("Modem Rental", 1, 12.00)),
        tax_rate=0.07,
        condition="perspective",
        angle_deg=10.0,
        seed=115,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_16",
        vendor="AT&T WIRELESS",
        category="utilities",
        invoice_number="AT-9401",
        iso_date="2026-11-01",
        display_date="11/01/2026",
        items=(("Unlimited Data Plan", 1, 75.00), ("International Pass", 1, 15.00)),
        tax_rate=0.09,
        condition="tilted",
        angle_deg=-8.5,
        seed=116,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_17",
        vendor="CITY WATER UTILITY",
        category="utilities",
        invoice_number="CW-1180",
        iso_date="2026-11-03",
        display_date="2026-11-03",
        items=(("Water Supply Base", 1, 42.50), ("Sewer Service", 1, 24.00)),
        tax_rate=0.04,
        condition="scanned_tilted",
        angle_deg=-8.0,
        seed=117,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_18",
        vendor="ACE HARDWARE",
        category="other",
        invoice_number="AH-6412",
        iso_date="2026-11-05",
        display_date="2026-11-05",
        items=(("Heavy Duty Tape", 2, 6.49), ("Tool Organizer", 1, 22.99)),
        tax_rate=0.085,
        condition="noisy_shadow",
        angle_deg=0.0,
        seed=118,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_19",
        vendor="UPS STORE",
        category="other",
        invoice_number="UP-8033",
        iso_date="2026-11-07",
        display_date="Nov 07, 2026",
        items=(("Ground Shipping", 1, 18.75), ("Bubble Wrap Roll", 1, 9.25)),
        tax_rate=0.08,
        condition="tilted",
        angle_deg=7.0,
        seed=119,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_20",
        vendor="PANERA BREAD",
        category="food",
        invoice_number="PB-3905",
        iso_date="2026-11-09",
        display_date="2026-11-09",
        items=(("Turkey Sandwich", 2, 10.95), ("Tomato Soup", 1, 6.75)),
        tax_rate=0.08,
        condition="perspective",
        angle_deg=-10.0,
        seed=120,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_21",
        vendor="SHELL STATION",
        category="travel",
        invoice_number="SH-5520",
        iso_date="2026-11-11",
        display_date="11/11/2026",
        items=(("Unleaded Fuel 12gal", 1, 46.80), ("Car Wash", 1, 11.00)),
        tax_rate=0.06,
        condition="noisy_shadow",
        angle_deg=0.0,
        seed=121,
    ),
    SyntheticReceiptSpec(
        receipt_id="receipt_22",
        vendor="BEST BUY BUSINESS",
        category="office",
        invoice_number="BY-7311",
        iso_date="2026-11-14",
        display_date="2026-11-14",
        items=(("Ergonomic Keyboard", 1, 89.00), ("Monitor Stand", 1, 44.50)),
        tax_rate=0.085,
        condition="perspective",
        angle_deg=11.0,
        seed=122,
    ),
)


def compute_receipt_totals(spec: SyntheticReceiptSpec) -> tuple[float, float, float, list[dict[str, Any]]]:
    """Compute exact item totals, subtotal, tax, and grand total for a receipt spec."""
    items_list: list[dict[str, Any]] = []
    subtotal = 0.0
    for desc, qty, unit_price in spec.items:
        line_total = round(qty * unit_price, 2)
        subtotal += line_total
        items_list.append(
            {
                "description": desc,
                "quantity": qty,
                "unit_price": round(unit_price, 2),
                "line_total": line_total,
            }
        )
    subtotal = round(subtotal, 2)
    tax = round(subtotal * spec.tax_rate, 2)
    total = round(subtotal + tax, 2)
    return subtotal, tax, total, items_list


def build_receipt_text_lines(spec: SyntheticReceiptSpec) -> list[str]:
    """Format receipt lines for rendering and ground-truth text comparison."""
    subtotal, tax, total, items_list = compute_receipt_totals(spec)
    lines = [
        spec.vendor,
        f"Invoice: {spec.invoice_number}",
        f"Date: {spec.display_date}",
        "----------------------------------------",
        "ITEM                     QTY      AMOUNT",
    ]
    for item in items_list:
        name = str(item["description"])[:22].ljust(22)
        qty = f"{item['quantity']}".rjust(4)
        amt = f"${item['line_total']:.2f}".rjust(11)
        lines.append(f"{name} {qty} {amt}")
    lines.extend(
        [
            "----------------------------------------",
            f"SUBTOTAL:                      ${subtotal:7.2f}",
            f"TAX:                           ${tax:7.2f}",
            f"TOTAL:                         ${total:7.2f}",
            "THANK YOU FOR YOUR BUSINESS",
        ]
    )
    return lines


def _render_base_paper_receipt(lines: list[str], width: int = 880) -> np.ndarray:
    """Render crisp dark receipt text onto an off-white paper canvas."""
    line_height = 48
    top_pad = 58
    bottom_pad = 52
    height = top_pad + bottom_pad + len(lines) * line_height
    paper = np.full((height, width, 3), (246, 244, 238), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_DUPLEX
    y = top_pad
    for idx, line in enumerate(lines):
        if idx == 0:
            scale, thickness = 1.15, 2
        elif line.startswith("TOTAL:"):
            scale, thickness = 0.92, 2
        else:
            scale, thickness = 0.78, 2
        cv2.putText(paper, line, (44, y), font, scale, (20, 20, 22), thickness, cv2.LINE_AA)
        y += line_height
    return paper


def _add_noise_and_lighting(
    image: np.ndarray,
    rng: np.random.Generator,
    shadow_strength: float = 0.25,
    gaussian_sigma: float = 6.0,
    speckle_prob: float = 0.002,
) -> np.ndarray:
    """Apply uneven illumination gradient, Gaussian noise, and speckle noise."""
    h, w = image.shape[:2]
    x_grad = np.linspace(1.0 - shadow_strength, 1.0, w, dtype=np.float32)
    y_grad = np.linspace(1.0, 1.0 - shadow_strength * 0.65, h, dtype=np.float32)
    gradient = np.outer(y_grad, x_grad)[:, :, None]

    noisy = image.astype(np.float32) * gradient
    if gaussian_sigma > 0:
        noisy += rng.normal(0.0, gaussian_sigma, size=image.shape).astype(np.float32)
    out = np.clip(noisy, 0, 255).astype(np.uint8)

    if speckle_prob > 0:
        mask = rng.random((h, w))
        out[mask < (speckle_prob / 2.0)] = 15
        out[mask > 1.0 - (speckle_prob / 2.0)] = 245
    return out


def _place_on_dark_desk(
    paper: np.ndarray,
    rng: np.random.Generator,
    angle_deg: float,
    perspective: bool,
) -> np.ndarray:
    """Place a receipt onto a larger dark background with rotation and optional perspective warp."""
    ph, pw = paper.shape[:2]
    canvas_h = int(ph * 1.45)
    canvas_w = int(pw * 1.50)

    desk = np.full((canvas_h, canvas_w, 3), (36, 40, 46), dtype=np.uint8)
    desk = np.clip(
        desk.astype(np.float32) + rng.normal(0.0, 4.0, size=desk.shape),
        0,
        255,
    ).astype(np.uint8)

    x0 = (canvas_w - pw) // 2
    y0 = (canvas_h - ph) // 2
    src_pts = np.array(
        [[0.0, 0.0], [float(pw - 1), 0.0], [float(pw - 1), float(ph - 1)], [0.0, float(ph - 1)]],
        dtype=np.float32,
    )

    cx = canvas_w / 2.0
    cy = canvas_h / 2.0
    dst_pts = np.array(
        [
            [float(x0), float(y0)],
            [float(x0 + pw - 1), float(y0)],
            [float(x0 + pw - 1), float(y0 + ph - 1)],
            [float(x0), float(y0 + ph - 1)],
        ],
        dtype=np.float32,
    )

    if perspective:
        inset_x = pw * 0.08
        inset_y = ph * 0.05
        dst_pts[0] += [inset_x, inset_y]
        dst_pts[1] += [-inset_x * 0.7, inset_y * 1.1]
        dst_pts[2] += [inset_x * 0.35, -inset_y * 0.6]
        dst_pts[3] += [-inset_x * 0.5, -inset_y * 0.4]

    if abs(angle_deg) > 0.01:
        rad = np.deg2rad(angle_deg)
        cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
        rot_matrix = np.array([[cos_a, sin_a], [-sin_a, cos_a]], dtype=np.float32)
        shifted = dst_pts - np.array([cx, cy], dtype=np.float32)
        dst_pts = (shifted @ rot_matrix.T) + np.array([cx, cy], dtype=np.float32)

    homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_paper = cv2.warpPerspective(paper, homography, (canvas_w, canvas_h), flags=cv2.INTER_CUBIC)
    mask_src = np.full((ph, pw), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(mask_src, homography, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST)

    composed = desk.copy()
    composed[warped_mask > 127] = warped_paper[warped_mask > 127]
    return composed


def render_synthetic_receipt(spec: SyntheticReceiptSpec) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one synthetic receipt image and its structured ground-truth metadata."""
    rng = np.random.default_rng(spec.seed)
    lines = build_receipt_text_lines(spec)
    paper = _render_base_paper_receipt(lines)

    if spec.condition == "clean":
        img = _add_noise_and_lighting(paper, rng, shadow_strength=0.08, gaussian_sigma=2.5, speckle_prob=0.0005)
    elif spec.condition == "noisy_shadow":
        img = _add_noise_and_lighting(paper, rng, shadow_strength=0.38, gaussian_sigma=9.0, speckle_prob=0.004)
    elif spec.condition == "scanned_tilted":
        noisy_paper = _add_noise_and_lighting(paper, rng, shadow_strength=0.14, gaussian_sigma=4.0, speckle_prob=0.001)
        # Keep the outermost 2px frame speckle-free so BORDER_REPLICATE does not streak a border speck.
        noisy_paper[:2, :] = paper[:2, :]
        noisy_paper[-2:, :] = paper[-2:, :]
        noisy_paper[:, :2] = paper[:, :2]
        noisy_paper[:, -2:] = paper[:, -2:]
        ph, pw = noisy_paper.shape[:2]
        rot_m = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), spec.angle_deg, 1.0)
        img = cv2.warpAffine(
            noisy_paper,
            rot_m,
            (pw, ph),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    elif spec.condition == "tilted":
        noisy_paper = _add_noise_and_lighting(paper, rng, shadow_strength=0.18, gaussian_sigma=5.0, speckle_prob=0.0015)
        img = _place_on_dark_desk(noisy_paper, rng, angle_deg=spec.angle_deg, perspective=False)
    elif spec.condition == "perspective":
        noisy_paper = _add_noise_and_lighting(paper, rng, shadow_strength=0.22, gaussian_sigma=6.0, speckle_prob=0.002)
        img = _place_on_dark_desk(noisy_paper, rng, angle_deg=spec.angle_deg, perspective=True)
    else:
        raise ValueError(f"Unsupported synthetic condition: {spec.condition}")

    subtotal, tax, total, items_list = compute_receipt_totals(spec)
    label: dict[str, Any] = {
        "receipt_id": spec.receipt_id,
        "vendor": spec.vendor,
        "category": spec.category,
        "invoice_number": spec.invoice_number,
        "date": spec.iso_date,
        "display_date": spec.display_date,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "items": items_list,
        "raw_text": "\n".join(lines),
        "condition": spec.condition,
        "angle_deg": spec.angle_deg,
        "spec": asdict(spec),
    }
    return img, label


def generate_synthetic_dataset(
    images_dir: Path = IMAGES_DIR,
    labels_dir: Path = LABELS_DIR,
    specs: tuple[SyntheticReceiptSpec, ...] = DEFAULT_RECEIPT_SPECS,
) -> list[dict[str, Path]]:
    """Generate synthetic receipt PNGs and JSON ground-truth labels on disk.

    Args:
        images_dir: Output directory for synthetic receipt PNG images.
        labels_dir: Output directory for ground-truth JSON label files.
        specs: Sequence of receipt specifications to render.

    Returns:
        List of dictionaries mapping 'image' and 'label' to generated Paths.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Path]] = []

    for spec in specs:
        image, label = render_synthetic_receipt(spec)
        image_path = images_dir / f"{spec.receipt_id}.png"
        label_path = labels_dir / f"{spec.receipt_id}.json"

        save_image(image, image_path)
        label_path.write_text(json.dumps(label, indent=2), encoding="utf-8")
        generated.append({"image": image_path, "label": label_path})

    logger.info(
        "Generated %d synthetic receipts in %s and labels in %s.",
        len(generated),
        images_dir,
        labels_dir,
    )
    return generated
