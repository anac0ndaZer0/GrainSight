"""
ybag_cellpose_full_automation.py

End-to-end batch pipeline:
SEM TIFF -> Cellpose masks -> filtered masks -> CSV measurements -> debug images.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import math
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch
from cellpose import models
from skimage.color import gray2rgb, label2rgb
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries


# USER SETTINGS
INPUT_FOLDER = Path("input_images")
RESULTS_FOLDER = Path("results")
CALIBRATION_FILE = Path("calibration.csv")
MODEL_NAME = "cpsam_v2"
USE_GPU = False
CPU_THREADS: int | None = None
SKIP_EXISTING_COMPLETE_RESULTS = True

SAVE_RAW_MASKS = True
SAVE_CLEAN_MASKS = True
SAVE_TRACE_IMAGES = True
SAVE_COLORED_GRAINS = True

DEFAULT_SCALE_BAR_LENGTH_UM = 5.0
DEFAULT_SCALE_BAR_PIXELS = 504.0
DEFAULT_ANNOTATION_START_ROW: int | None = 860

AUTO_DETECT_INFORMATION_BAR = True

AUTO_CROP_SEARCH_BOTTOM_FRACTION = 0.35

AUTO_CROP_DARKNESS_RATIO = 0.35

AUTO_CROP_MIN_CONSECUTIVE_ROWS = 12

FLOW_THRESHOLD = 0.4
CELLPROB_THRESHOLD = 0.0
CELLPOSE_MIN_SIZE_PIXELS = 15
CELLPOSE_DIAMETER = 60
CELLPOSE_NITER = None
MAX_SIZE_FRACTION = 0.8
BATCH_SIZE = 1
TILE_OVERLAP = 0.1
AUGMENT = False
NORMALIZE = True

EXCLUDE_EDGE_GRAINS = True
MIN_GRAIN_AREA_PIXELS = 50
TRACE_LINE_WIDTH_PIXELS = 2
TRACE_DPI = 200

RAW_MASK_FOLDER = RESULTS_FOLDER / "raw_masks"
CLEAN_MASK_FOLDER = RESULTS_FOLDER / "clean_masks"
CSV_FOLDER = RESULTS_FOLDER / "csv"
TRACE_FOLDER = RESULTS_FOLDER / "trace_overlays"
COLORED_FOLDER = RESULTS_FOLDER / "colored_grains"
LOG_FILE = RESULTS_FOLDER / "processing_log.csv"
SUMMARY_FILE = RESULTS_FOLDER / "batch_summary.csv"


@dataclass(frozen=True)
class Calibration:
    scale_bar_um: float
    scale_bar_pixels: float
    annotation_start_row: int | None

    @property
    def um_per_pixel(self) -> float:
        if self.scale_bar_pixels <= 0:
            raise ValueError("Scale-bar pixel length must be greater than zero.")
        return self.scale_bar_um / self.scale_bar_pixels


@dataclass(frozen=True)
class OutputPaths:
    raw_mask: Path
    clean_mask: Path
    csv: Path
    trace: Path
    colored: Path


def create_output_folders() -> None:
    for folder in (
        RESULTS_FOLDER, RAW_MASK_FOLDER, CLEAN_MASK_FOLDER, CSV_FOLDER,
        TRACE_FOLDER, COLORED_FOLDER,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def find_sem_images(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Input folder does not exist: {folder.resolve()}")
    images = []
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        if path.stem.lower().endswith(("_masks", "_mask", "_clean_mask")):
            continue
        images.append(path)
    return sorted(images, key=lambda p: p.name.lower())


def load_calibration_table(path: Path) -> dict[str, Calibration]:
    calibrations: dict[str, Calibration] = {}
    if not path.exists():
        print(f"No calibration.csv found; using defaults: {path.resolve()}")
        return calibrations

    table = pd.read_csv(path)
    required = {"filename", "scale_bar_um", "scale_bar_pixels"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    for _, row in table.iterrows():
        filename = str(row["filename"]).strip()
        if not filename:
            continue
        raw_annotation = row.get("annotation_start_row", np.nan)
        annotation = None if pd.isna(raw_annotation) or str(raw_annotation).strip() == "" else int(float(raw_annotation))
        calibrations[filename.lower()] = Calibration(
            float(row["scale_bar_um"]),
            float(row["scale_bar_pixels"]),
            annotation,
        )
    return calibrations


def calibration_for_image(path: Path, table: dict[str, Calibration]) -> Calibration:
    return table.get(path.name.lower(), Calibration(
        DEFAULT_SCALE_BAR_LENGTH_UM,
        DEFAULT_SCALE_BAR_PIXELS,
        DEFAULT_ANNOTATION_START_ROW,
    ))


def output_paths(image_path: Path) -> OutputPaths:
    stem = image_path.stem
    return OutputPaths(
        RAW_MASK_FOLDER / f"{stem}_masks.tif",
        CLEAN_MASK_FOLDER / f"{stem}_clean_mask.tif",
        CSV_FOLDER / f"{stem}_cellpose.csv",
        TRACE_FOLDER / f"{stem}_final_traces.png",
        COLORED_FOLDER / f"{stem}_final_grains.png",
    )


def required_outputs_exist(paths: OutputPaths) -> bool:
    required = [paths.csv]
    if SAVE_RAW_MASKS: required.append(paths.raw_mask)
    if SAVE_CLEAN_MASKS: required.append(paths.clean_mask)
    if SAVE_TRACE_IMAGES: required.append(paths.trace)
    if SAVE_COLORED_GRAINS: required.append(paths.colored)
    return all(p.exists() for p in required)


def load_sem_image(path: Path) -> np.ndarray:
    image = tifffile.imread(path)
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        return image[..., :3]
    raise ValueError(f"Unsupported image shape for {path.name}: {image.shape}")


def detect_information_bar_start(
    image: np.ndarray,
) -> int | None:
    """
    Detect the top row of a dark SEM information bar near the image bottom.

    """
    if image.ndim == 3:
        analysis_image = image[..., :3].astype(np.float32).mean(axis=2)
    else:
        analysis_image = image.astype(np.float32)

    height = analysis_image.shape[0]
    search_start = max(
        1,
        int(round(height * (1.0 - AUTO_CROP_SEARCH_BOTTOM_FRACTION))),
    )

    row_medians = np.median(analysis_image, axis=1)

    reference_top = max(0, int(round(height * 0.15)))
    reference_bottom = max(reference_top + 1, int(round(height * 0.65)))
    reference_median = float(
        np.median(row_medians[reference_top:reference_bottom])
    )

    if not np.isfinite(reference_median) or reference_median <= 0:
        return None

    dark_threshold = reference_median * AUTO_CROP_DARKNESS_RATIO
    dark_rows = row_medians[search_start:] <= dark_threshold

    run_start: int | None = None
    run_length = 0

    for offset, is_dark in enumerate(dark_rows):
        if is_dark:
            if run_start is None:
                run_start = search_start + offset
            run_length += 1

            if run_length >= AUTO_CROP_MIN_CONSECUTIVE_ROWS:
                return run_start
        else:
            run_start = None
            run_length = 0

    return None


def crop_for_cellpose(
    image: np.ndarray,
    annotation_start_row: int | None,
) -> tuple[np.ndarray, int]:
    """
    Crop the bottom SEM information bar without changing image scale.

    """
    detected_row: int | None = None

    if AUTO_DETECT_INFORMATION_BAR:
        detected_row = detect_information_bar_start(image)

    crop_row = (
        detected_row
        if detected_row is not None
        else annotation_start_row
    )

    if crop_row is None:
        return image, image.shape[0]

    if not 0 < crop_row <= image.shape[0]:
        raise ValueError(
            f"Invalid annotation_start_row={crop_row} "
            f"for height {image.shape[0]}"
        )

    crop_source = (
        "automatic detection"
        if detected_row is not None
        else "configured fallback"
    )
    print(f"Information-bar crop row: {crop_row} ({crop_source})")

    return image[:crop_row, ...], crop_row


def run_cellpose(model: models.CellposeModel, image: np.ndarray) -> np.ndarray:
    result = model.eval(
        image,
        batch_size=BATCH_SIZE,
        normalize=NORMALIZE,
        diameter=CELLPOSE_DIAMETER,
        niter=CELLPOSE_NITER,
        max_size_fraction=MAX_SIZE_FRACTION,
        flow_threshold=FLOW_THRESHOLD,
        cellprob_threshold=CELLPROB_THRESHOLD,
        min_size=CELLPOSE_MIN_SIZE_PIXELS,
        augment=AUGMENT,
        tile_overlap=TILE_OVERLAP,
    )   
    masks = np.asarray(result[0])
    if masks.ndim != 2:
        raise ValueError(f"Cellpose returned {masks.shape}; expected 2D mask.")
    return masks.astype(np.int32, copy=False)


def restore_full_mask(cropped_mask: np.ndarray, original_shape: tuple[int, ...], retained_height: int) -> np.ndarray:
    full = np.zeros(original_shape[:2], dtype=np.int32)
    full[:retained_height, :] = cropped_mask
    return full


def count_labels(labels: np.ndarray) -> int:
    values = np.unique(labels)
    return int(np.count_nonzero(values))


def labels_to_remove(labels: np.ndarray, retained_height: int) -> tuple[set[int], dict[str, int]]:
    rejected: set[int] = set()
    counts = {"edge": 0, "annotation_cutoff": 0, "tiny": 0}

    if EXCLUDE_EDGE_GRAINS:
        arrays = [labels[0, :], labels[:, 0], labels[:, -1], labels[retained_height - 1, :]]
        edge_ids = set(map(int, np.unique(np.concatenate(arrays))))
        edge_ids.discard(0)
        rejected.update(edge_ids)
        counts["edge"] = len(edge_ids)

    if retained_height < labels.shape[0]:
        annotation_ids = set(map(int, np.unique(labels[retained_height:, :])))
        annotation_ids.discard(0)
        counts["annotation_cutoff"] = len(annotation_ids - rejected)
        rejected.update(annotation_ids)

    tiny_ids = {int(r.label) for r in regionprops(labels) if r.area < MIN_GRAIN_AREA_PIXELS}
    counts["tiny"] = len(tiny_ids - rejected)
    rejected.update(tiny_ids)
    return rejected, counts


def create_clean_labels(raw_labels: np.ndarray, rejected: set[int]) -> np.ndarray:
    clean = np.zeros_like(raw_labels, dtype=np.int32)
    accepted = [int(v) for v in np.unique(raw_labels) if v != 0 and int(v) not in rejected]
    for new_id, old_id in enumerate(accepted, start=1):
        clean[raw_labels == old_id] = new_id
    return clean


def measure_grains(clean_labels: np.ndarray, calibration: Calibration) -> pd.DataFrame:
    rows = []
    upp = calibration.um_per_pixel
    for r in regionprops(clean_labels):
        area_px = float(r.area)
        perimeter_px = float(r.perimeter)
        area_um2 = area_px * upp**2
        perimeter_um = perimeter_px * upp
        size_um = math.sqrt(4.0 * area_um2 / math.pi)
        roundness = 4.0 * math.pi * area_px / perimeter_px**2 if perimeter_px > 0 else np.nan
        rows.append({
            "ID": int(r.label),
            "Size_um": size_um,
            "Roundness": roundness,
            "Area_um2": area_um2,
            "Perimeter_um": perimeter_um,
        })
    return pd.DataFrame(rows, columns=["ID", "Size_um", "Roundness", "Area_um2", "Perimeter_um"])


def save_csv_safely(data: pd.DataFrame, path: Path) -> None:
    try:
        data.to_csv(path, index=False)
    except PermissionError as exc:
        raise PermissionError(f"Cannot write {path}; close it in Excel first.") from exc


def normalize_for_display(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 2:
        g = a.astype(np.float32)
        lo, hi = np.percentile(g, (1, 99))
        g = np.clip((g - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(g)
        return gray2rgb(g)
    rgb = a[..., :3].astype(np.float32)
    lo, hi = np.percentile(rgb, (1, 99))
    return np.clip((rgb - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(rgb)


def thicken_boundaries(boundaries: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return boundaries
    thick = boundaries.copy()
    radius = width - 1
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = np.roll(boundaries, (dy, dx), axis=(0, 1))
            if dy > 0: shifted[:dy, :] = False
            elif dy < 0: shifted[dy:, :] = False
            if dx > 0: shifted[:, :dx] = False
            elif dx < 0: shifted[:, dx:] = False
            thick |= shifted
    return thick


def save_trace_overlay(source: np.ndarray, clean: np.ndarray, path: Path) -> None:
    bg = normalize_for_display(source)
    boundaries = find_boundaries(clean, connectivity=1, mode="inner")
    boundaries = thicken_boundaries(boundaries, TRACE_LINE_WIDTH_PIXELS)
    overlay = bg.copy()
    overlay[boundaries] = [1.0, 0.0, 0.0]
    plt.figure(figsize=(12, 9))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=TRACE_DPI, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_colored_grains(clean: np.ndarray, path: Path) -> None:
    colored = label2rgb(clean, bg_label=0, bg_color=(0, 0, 0))
    plt.figure(figsize=(12, 9))
    plt.imshow(colored)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=TRACE_DPI, bbox_inches="tight", pad_inches=0)
    plt.close()


def write_label_tiff(path: Path, labels: np.ndarray) -> None:
    dtype = np.uint16 if int(labels.max()) <= np.iinfo(np.uint16).max else np.uint32
    tifffile.imwrite(path, labels.astype(dtype), compression="zlib")


LOG_COLUMNS = [
    "image", "status", "scale_bar_um", "scale_bar_pixels", "um_per_pixel",
    "annotation_start_row", "raw_masks", "excluded_edge", "excluded_annotation",
    "excluded_tiny", "accepted_grains", "mean_size_um", "median_size_um",
    "std_size_um", "min_size_um", "max_size_um", "runtime_seconds", "error",
]


def initialize_log() -> None:
    if LOG_FILE.exists():
        return
    with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=LOG_COLUMNS).writeheader()


def append_log(record: dict[str, object]) -> None:
    normalized = {c: record.get(c, "") for c in LOG_COLUMNS}
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=LOG_COLUMNS).writerow(normalized)


def measurement_summary(data: pd.DataFrame) -> dict[str, float | int]:
    if data.empty:
        return {"accepted_grains": 0, "mean_size_um": np.nan, "median_size_um": np.nan,
                "std_size_um": np.nan, "min_size_um": np.nan, "max_size_um": np.nan}
    return {
        "accepted_grains": int(len(data)),
        "mean_size_um": float(data["Size_um"].mean()),
        "median_size_um": float(data["Size_um"].median()),
        "std_size_um": float(data["Size_um"].std()),
        "min_size_um": float(data["Size_um"].min()),
        "max_size_um": float(data["Size_um"].max()),
    }


def main() -> None:
    create_output_folders()
    initialize_log()

    if CPU_THREADS is not None:
        if CPU_THREADS < 1:
            raise ValueError("CPU_THREADS must be >= 1 or None.")
        torch.set_num_threads(CPU_THREADS)

    images = find_sem_images(INPUT_FOLDER)
    if not images:
        print(f"No SEM TIFF files found in {INPUT_FOLDER.resolve()}")
        return

    calibration_table = load_calibration_table(CALIBRATION_FILE)

    print("Loading Cellpose model once for the full batch...")
    print(f"Model: {MODEL_NAME}")
    print(f"Requested GPU: {USE_GPU}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Images found: {len(images)}")

    model = models.CellposeModel(gpu=USE_GPU, pretrained_model=MODEL_NAME)

    batch_start = time.perf_counter()
    successful = failed = skipped = 0
    summary_rows: list[dict[str, object]] = []

    for index, image_path in enumerate(images, start=1):
        paths = output_paths(image_path)
        calibration = calibration_for_image(image_path, calibration_table)

        print("\n" + "=" * 72)
        print(f"[{index}/{len(images)}] {image_path.name}")
        print(f"Calibration: {calibration.scale_bar_um:g} um / {calibration.scale_bar_pixels:g} px = {calibration.um_per_pixel:.8f} um/px")
        print(f"Configured annotation fallback: {calibration.annotation_start_row}")

        if SKIP_EXISTING_COMPLETE_RESULTS and required_outputs_exist(paths):
            print("All requested outputs already exist; skipping.")
            skipped += 1
            continue

        start = time.perf_counter()
        try:
            source = load_sem_image(image_path)
            cropped, retained_height = crop_for_cellpose(source, calibration.annotation_start_row)
            print(f"Source dimensions: {source.shape[1]} x {source.shape[0]}")
            print(f"Cellpose dimensions: {cropped.shape[1]} x {cropped.shape[0]}")

            cropped_masks = run_cellpose(model, cropped)
            raw = restore_full_mask(cropped_masks, source.shape, retained_height)
            raw_count = count_labels(raw)
            rejected, reject_counts = labels_to_remove(raw, retained_height)
            clean = create_clean_labels(raw, rejected)
            measurements = measure_grains(clean, calibration)
            stats = measurement_summary(measurements)

            if SAVE_RAW_MASKS: write_label_tiff(paths.raw_mask, raw)
            if SAVE_CLEAN_MASKS: write_label_tiff(paths.clean_mask, clean)
            save_csv_safely(measurements, paths.csv)
            if SAVE_TRACE_IMAGES: save_trace_overlay(source, clean, paths.trace)
            if SAVE_COLORED_GRAINS: save_colored_grains(clean, paths.colored)

            runtime = time.perf_counter() - start
            successful += 1
            record = {
                "image": image_path.name,
                "status": "success",
                "scale_bar_um": calibration.scale_bar_um,
                "scale_bar_pixels": calibration.scale_bar_pixels,
                "um_per_pixel": calibration.um_per_pixel,
                "annotation_start_row": calibration.annotation_start_row,
                "raw_masks": raw_count,
                "excluded_edge": reject_counts["edge"],
                "excluded_annotation": reject_counts["annotation_cutoff"],
                "excluded_tiny": reject_counts["tiny"],
                **stats,
                "runtime_seconds": round(runtime, 3),
                "error": "",
            }
            append_log(record)
            summary_rows.append(record)

            print(f"Raw Cellpose masks: {raw_count}")
            print(f"Accepted grains: {stats['accepted_grains']}")
            print(f"Excluded: edge={reject_counts['edge']}, annotation={reject_counts['annotation_cutoff']}, tiny={reject_counts['tiny']}")
            if not measurements.empty:
                print(f"Mean ECD: {stats['mean_size_um']:.4f} um")
                print(f"Median ECD: {stats['median_size_um']:.4f} um")
            print(f"CSV: {paths.csv.resolve()}")
            print(f"Runtime: {runtime / 60:.2f} minutes")

        except Exception as exc:
            runtime = time.perf_counter() - start
            failed += 1
            error = f"{type(exc).__name__}: {exc}"
            print(f"FAILED: {error}")
            traceback.print_exc()
            record = {
                "image": image_path.name,
                "status": "failed",
                "scale_bar_um": calibration.scale_bar_um,
                "scale_bar_pixels": calibration.scale_bar_pixels,
                "um_per_pixel": calibration.um_per_pixel,
                "annotation_start_row": calibration.annotation_start_row,
                "runtime_seconds": round(runtime, 3),
                "error": error,
            }
            append_log(record)
            summary_rows.append(record)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(SUMMARY_FILE, index=False)

    total = time.perf_counter() - batch_start
    print("\n" + "=" * 72)
    print("BATCH COMPLETE")
    print(f"Successful: {successful}")
    print(f"Skipped:    {skipped}")
    print(f"Failed:     {failed}")
    print(f"Total time: {total / 60:.2f} minutes")
    print(f"Results:    {RESULTS_FOLDER.resolve()}")
    print(f"Log:        {LOG_FILE.resolve()}")
    print(f"Summary:    {SUMMARY_FILE.resolve()}")


if __name__ == "__main__":
    main()
