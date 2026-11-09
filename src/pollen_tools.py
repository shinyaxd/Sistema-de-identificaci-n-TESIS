from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from skimage import color, exposure, feature, filters, io, measure, morphology, transform, util
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

import io as sys_io 
import torch
import pickle
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from skimage.segmentation import clear_border
import scipy.ndimage as ndimage
from skimage.filters import threshold_local

from segment_anything import sam_model_registry, SamPredictor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# Variable global para no recargar el modelo en cada foto
SAM_PREDICTOR = None


def _normalize_rgb_array(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    if array.shape[-1] == 4:
        array = array[..., :3]
    array = array.astype(np.float32)
    if array.max(initial=0) > 1.0:
        array = array / 255.0
    return np.clip(array, 0, 1)


def _jpeg_size(path: Path) -> tuple[int, int, str]:
    with path.open("rb") as file:
        if file.read(2) != b"\xff\xd8":
            raise ValueError("not a jpeg file")
        while True:
            byte = file.read(1)
            while byte and byte != b"\xff":
                byte = file.read(1)
            marker = file.read(1)
            while marker == b"\xff":
                marker = file.read(1)
            if not marker:
                break
            if marker in [bytes([item]) for item in [0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF]]:
                file.read(3)
                height = int.from_bytes(file.read(2), "big")
                width = int.from_bytes(file.read(2), "big")
                return width, height, "JPEG"
            length = int.from_bytes(file.read(2), "big")
            file.seek(length - 2, 1)
    raise ValueError("jpeg size not found")


def _png_size(path: Path) -> tuple[int, int, str]:
    with path.open("rb") as file:
        if file.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("not a png file")
        file.read(8)
        width = int.from_bytes(file.read(4), "big")
        height = int.from_bytes(file.read(4), "big")
        return width, height, "PNG"


def image_info(path: str | Path) -> tuple[int, int, str]:
    path = Path(path)
    try:
        from PIL import Image
        with Image.open(path) as img:
            width, height = img.size
            return width, height, img.mode
    except Exception:
        pass

    if path.suffix.lower() in {".jpg", ".jpeg"}:
        return _jpeg_size(path)
    if path.suffix.lower() == ".png":
        return _png_size(path)

    rgb = load_rgb(path)
    height, width = rgb.shape[:2]
    return width, height, "RGB"


def resolve_project_dir() -> Path:
    cwd = Path.cwd()
    return cwd.parent if cwd.name == "notebooks" else cwd


def build_catalog(data_dir: Path, project_dir: Path | None = None) -> pd.DataFrame:
    records = []
    data_dir = Path(data_dir).resolve()
    project_dir = Path(project_dir or data_dir.parent).resolve()
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            path = path.resolve()
            width, height, mode = image_info(path)
            records.append(
                {
                    "species": path.parent.name,
                    "file_name": path.name,
                    "path": str(path),
                    "relative_path": str(path.relative_to(project_dir)),
                    "stem": path.stem,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "megapixels": round(width * height / 1_000_000, 3),
                    "aspect_ratio": round(width / height, 3),
                    "file_size_mb": round(path.stat().st_size / (1024**2), 3),
                }
            )
    return pd.DataFrame(records)


def load_rgb(path: str | Path) -> np.ndarray:
    path = Path(path)
    errors = []

    try:
        from PIL import Image
        with Image.open(path) as img:
            return _normalize_rgb_array(np.asarray(img.convert("RGB")))
    except Exception as exc:
        errors.append(f"Pillow: {type(exc).__name__}: {exc}")

    try:
        import matplotlib.image as mpimg
        return _normalize_rgb_array(mpimg.imread(path))
    except Exception as exc:
        errors.append(f"matplotlib: {type(exc).__name__}: {exc}")

    try:
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cv2.imread returned None")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return _normalize_rgb_array(image)
    except Exception as exc:
        errors.append(f"OpenCV: {type(exc).__name__}: {exc}")

    joined_errors = "\n".join(f"- {item}" for item in errors)
    raise ImportError(
        f"Archivo: {path}\nIntentos:\n{joined_errors}"
    )


def image_quality_metrics(path: str | Path) -> dict[str, float]:
    rgb = load_rgb(path)
    gray = color.rgb2gray(rgb)
    hist, _ = np.histogram(gray, bins=64, range=(0, 1), density=True)
    hist = hist / (hist.sum() + 1e-12)
    q01, q50, q99 = np.quantile(gray, [0.01, 0.50, 0.99])
    return {
        "mean_intensity": float(gray.mean()),
        "std_intensity": float(gray.std()),
        "p01_intensity": float(q01),
        "median_intensity": float(q50),
        "p99_intensity": float(q99),
        "robust_contrast": float(q99 - q01),
        "entropy": float(-(hist * np.log2(hist + 1e-12)).sum()),
    }


def add_quality_metrics(catalog: pd.DataFrame) -> pd.DataFrame:
    quality = pd.DataFrame([image_quality_metrics(path) for path in catalog["path"]])
    return pd.concat([catalog.reset_index(drop=True), quality], axis=1)


def border_fraction(mask: np.ndarray, frac: float = 0.04) -> float:
    h, w = mask.shape
    band = max(2, int(min(h, w) * frac))
    border = np.concatenate(
        [
            mask[:band, :].ravel(),
            mask[-band:, :].ravel(),
            mask[:, :band].ravel(),
            mask[:, -band:].ravel(),
        ]
    )
    return float(border.mean())


def choose_foreground(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    candidates = []
    for mask in [mask_a, mask_b]:
        area = float(mask.mean())
        border = border_fraction(mask)
        score = abs(area - 0.20) + 2.5 * border
        candidates.append((score, mask))
    return min(candidates, key=lambda item: item[0])[1]


def largest_component(mask: np.ndarray) -> np.ndarray:
    """
    V17 OPTIMIZADA: Extrae la pieza más grande aplicando morfología local.
    Evita colapsar la RAM al no operar sobre toda la imagen en 4K.
    """
    labels = measure.label(mask)
    if labels.max() == 0:
        return mask
        
    total_area = mask.shape[0] * mask.shape[1]
    props = measure.regionprops(labels)
    cy, cx = mask.shape[0] // 2, mask.shape[1] // 2
    
    # Filtro: Ignorar polvillo y fondos completos
    valid_regions = [r for r in props if (total_area * 0.0005) < r.area < (total_area * 0.98)]
    
    if not valid_regions:
        valid_regions = props 
    
    # Priorizamos lo más central
    region = min(valid_regions, key=lambda r: (r.centroid[0]-cy)**2 + (r.centroid[1]-cx)**2)
    
    final_mask = (labels == region.label)
    
    # --- Morfología Aislada y Rápida ---
    minr, minc, maxr, maxc = region.bbox
    box_mask = final_mask[minr:maxr, minc:maxc]
    
    # Rellenamos y cerramos solo en la cajita pequeña (milisegundos)
    box_mask = ndimage.binary_fill_holes(box_mask)
    box_mask = morphology.binary_closing(box_mask, morphology.disk(7))
    
    final_mask[minr:maxr, minc:maxc] = box_mask
    return final_mask


def otsu_mask(rgb: np.ndarray) -> np.ndarray:
    gray = color.rgb2gray(rgb)
    gray = exposure.equalize_adapthist(gray, clip_limit=0.04)
    local_thresh = threshold_local(gray, block_size=51, offset=0.02)
    binary = gray < local_thresh
    binary = clear_border(binary)
    inv_binary = clear_border(gray > local_thresh)
    mask = choose_foreground(binary, inv_binary)
    return largest_component(mask)


def resize_long_side(rgb: np.ndarray, max_side: int = 384) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return rgb, scale
    resized = transform.resize(
        rgb,
        (int(round(h * scale)), int(round(w * scale))),
        anti_aliasing=True,
        preserve_range=True,
    )
    return resized.astype(np.float32), scale


def dbscan_mask(
    rgb: np.ndarray, eps: float = 0.055, min_samples: int = 25, 
    max_side: int = 384, spatial_weight: float = 1.0, intensity_weight: float = 0.65
) -> np.ndarray:
    small, scale = resize_long_side(rgb, max_side=max_side)
    base_mask = otsu_mask(small)
    gray = color.rgb2gray(small)
    ys, xs = np.where(base_mask)

    if len(xs) < min_samples:
        return transform.resize(base_mask.astype(float), rgb.shape[:2], order=0, anti_aliasing=False) > 0.5

    h, w = gray.shape
    features_for_dbscan = np.column_stack(
        [
            spatial_weight * xs / max(w - 1, 1),
            spatial_weight * ys / max(h - 1, 1),
            intensity_weight * gray[ys, xs],
        ]
    )
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features_for_dbscan)
    valid_labels = [label for label in np.unique(labels) if label != -1]

    if not valid_labels:
        mask_small = base_mask
    else:
        scored = []
        for label in valid_labels:
            cluster_mask = np.zeros_like(base_mask, dtype=bool)
            cluster_mask[ys[labels == label], xs[labels == label]] = True
            score = cluster_mask.sum() * (1.0 - border_fraction(cluster_mask))
            scored.append((score, cluster_mask))
        mask_small = largest_component(max(scored, key=lambda item: item[0])[1])

    if scale == 1.0:
        return mask_small
    return transform.resize(mask_small.astype(float), rgb.shape[:2], order=0, anti_aliasing=False) > 0.5


def init_sam(model_type="vit_b", checkpoint_path=None):
    global SAM_PREDICTOR
    if SAM_PREDICTOR is not None:
        return
        
    if checkpoint_path is None:
        root = resolve_project_dir()
        checkpoint_path = str(root / "sam_vit_b_01ec64.pth")
    else:
        checkpoint_path = str(checkpoint_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)
    SAM_PREDICTOR = SamPredictor(sam)


def sam_segmentation(rgb: np.ndarray) -> np.ndarray:
    if SAM_PREDICTOR is None:
        init_sam()
    
    img_uint8 = (rgb * 255).astype(np.uint8)
    SAM_PREDICTOR.set_image(img_uint8)
    h, w = img_uint8.shape[:2]
    
    # --- LA VERSIÓN DEFINITIVA (Multi-Otsu + Punto Inmortal) ---
    scale = min(1.0, 600 / max(h, w))
    if scale < 1.0:
        small_rgb = transform.resize(rgb, (int(h * scale), int(w * scale)), anti_aliasing=True)
    else:
        small_rgb = rgb
        
    small_h, small_w = small_rgb.shape[:2]
    gray = color.rgb2gray(small_rgb)
    
    mask_light = gray > 0.15
    mask_light = ndimage.binary_fill_holes(mask_light)
    if mask_light.mean() < 0.98: 
        erode_radius = int(max(small_h, small_w) * 0.02) 
        mask_light = morphology.binary_erosion(mask_light, morphology.disk(erode_radius))
    if not np.any(mask_light):
        mask_light = np.ones_like(gray, dtype=bool)
        
    lab = color.rgb2lab(small_rgb)
    a_chan = lab[:, :, 1]
    darkness = 1.0 - gray
    
    valid_gray = gray[mask_light]
    if len(valid_gray) > 0:
        try:
            thresholds = filters.threshold_multiotsu(valid_gray, classes=3)
            lightest_thresh = thresholds[1] 
        except:
            lightest_thresh = np.percentile(valid_gray, 85)
            
        bg_mask = mask_light & (gray >= lightest_thresh)
        
        if np.any(bg_mask):
            bg_a = np.median(a_chan[bg_mask])
            bg_d = np.median(darkness[bg_mask])
        else:
            bg_a, bg_d = 0, 0
            
        norm_a = np.clip(a_chan - bg_a, 0, None)
        norm_d = np.clip(darkness - bg_d, 0, None)
        
        if norm_a.max() > 0: norm_a = norm_a / norm_a.max()
        if norm_d.max() > 0: norm_d = norm_d / norm_d.max()
        
        signal = norm_a * norm_d
    else:
        signal = np.zeros_like(gray)
        
    signal[~mask_light] = 0
    
    active_signal = signal[mask_light]
    if len(active_signal) > 0 and active_signal.max() > 0.05:
        clipped_signal = np.clip(active_signal, 0, np.percentile(active_signal, 99))
        thresh = filters.threshold_otsu(clipped_signal)
        blob = signal > (thresh * 0.30)
    else:
        blob = np.zeros_like(signal, dtype=bool)
        
    blob = ndimage.binary_fill_holes(blob)
    disk_close = max(2, int(15 * scale))
    blob = morphology.binary_closing(blob, morphology.disk(disk_close))
    
    labels = measure.label(blob)
    props = measure.regionprops(labels)
    
    total_area = small_h * small_w
    cy, cx = small_h // 2, small_w // 2
    
    valid_regions = []
    for r in props:
        if r.area < (total_area * 0.0005) or r.area > (total_area * 0.98):
            continue
        perim = r.perimeter if r.perimeter > 0 else 1.0
        circularity = (4 * np.pi * r.area) / (perim ** 2)
        if circularity < 0.10:
            continue
        valid_regions.append(r)
    
    expected_area = 0
    
    if valid_regions:
        def score_region(r):
            dist = np.sqrt((r.centroid[0] - cy)**2 + (r.centroid[1] - cx)**2)
            dist_norm = dist / max(small_h, small_w)
            perim = r.perimeter if r.perimeter > 0 else 1.0
            circularity = (4 * np.pi * r.area) / (perim ** 2)
            solidity = r.area / r.convex_area if r.convex_area > 0 else 0
            return (r.area * (circularity ** 2.0) * solidity) / (dist_norm + 0.05)
            
        best_region = max(valid_regions, key=score_region)
        expected_area = best_region.area * (1 / (scale ** 2))
        
        minr, minc, maxr, maxc = best_region.bbox
        
        orig_minr, orig_minc = int(minr / scale), int(minc / scale)
        orig_maxr, orig_maxc = int(maxr / scale), int(maxc / scale)
        
        pad_y = int((orig_maxr - orig_minr) * 0.12)
        pad_x = int((orig_maxc - orig_minc) * 0.12)
        min_pad = int(max(h, w) * 0.03)
        pad_y = max(pad_y, min_pad)
        pad_x = max(pad_x, min_pad)
        
        input_box = np.array([
            max(0, orig_minc - pad_x), max(0, orig_minr - pad_y),
            min(w, orig_maxc + pad_x), min(h, orig_maxr + pad_y)
        ])
        
        p_cy, p_cx = int(best_region.centroid[0]), int(best_region.centroid[1])
        
        # EL PUNTO INMORTAL
        if signal[p_cy, p_cx] < (signal.max() * 0.5):
            y_coords, x_coords = np.where(labels == best_region.label)
            best_idx = np.argmax(signal[y_coords, x_coords])
            p_cy, p_cx = y_coords[best_idx], x_coords[best_idx]
            
        input_point = np.array([[int(p_cx / scale), int(p_cy / scale)]])
        input_label = np.array([1])
        
        masks, scores, _ = SAM_PREDICTOR.predict(
            point_coords=input_point,
            point_labels=input_label,
            box=input_box[None, :],
            multimask_output=True, 
        )
    else:
        masks, scores, _ = SAM_PREDICTOR.predict(
            point_coords=np.array([[w//2, h//2]]), 
            point_labels=np.array([1]), 
            multimask_output=True
        )
        expected_area = total_area * 0.10 * (1 / (scale ** 2))
    
    best_mask = None
    best_area_diff = float('inf')
    
    for i, mask in enumerate(masks):
        area = mask.sum()
        if area < (h * w * 0.0005) or area > (h * w * 0.98):
            continue
        area_diff = abs(area - expected_area)
        if area_diff < best_area_diff:
            best_area_diff = area_diff
            best_mask = mask

    if best_mask is None:
        best_mask = masks[np.argmin([abs(m.sum() - expected_area) for m in masks])]
        
    return largest_component(best_mask)


def bbox_from_mask(mask: np.ndarray, padding: float = 0.08) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    h, w = mask.shape
    if len(xs) == 0:
        side = int(min(h, w) * 0.8)
        y0 = max((h - side) // 2, 0)
        x0 = max((w - side) // 2, 0)
        return y0, y0 + side, x0, x0 + side

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad = int(max(y1 - y0, x1 - x0) * padding)
    return max(y0 - pad, 0), min(y1 + pad, h), max(x0 - pad, 0), min(x1 + pad, w)


def crop_pollen(
    rgb: np.ndarray,
    method: str = "sam", 
    output_size: int = 160,
    padding: float = 0.08,
    **kwargs,
) -> dict:
    if method == "dbscan":
        mask = dbscan_mask(rgb, **kwargs)
    elif method == "otsu":
        mask = otsu_mask(rgb)
    elif method == "sam":
        mask = sam_segmentation(rgb)
    else:
        raise ValueError("method must be 'otsu', 'dbscan' or 'sam'")

    y0, y1, x0, x1 = bbox_from_mask(mask, padding=padding)
    crop = rgb[y0:y1, x0:x1]
    
    crop_resized = transform.resize(crop, (output_size, output_size), anti_aliasing=True, preserve_range=True)
    
    return {
        "mask": mask,
        "bbox": (y0, y1, x0, x1),
        "crop": crop,
        "crop_resized": np.clip(crop_resized, 0, 1).astype(np.float32),
    }


def save_crops(
    catalog: pd.DataFrame, crop_dir: Path, method: str = "sam", output_size: int = 160, **crop_kwargs
) -> pd.DataFrame:
    crop_records = []
    for row in catalog.itertuples(index=False):
        rgb = load_rgb(row.path)
        result = crop_pollen(rgb, method=method, output_size=output_size, **crop_kwargs)
        species_dir = crop_dir / row.species
        species_dir.mkdir(parents=True, exist_ok=True)
        crop_path = species_dir / f"{row.stem}_{method}_{output_size}.png"
        io.imsave(crop_path, util.img_as_ubyte(result["crop_resized"]))
        y0, y1, x0, x1 = result["bbox"]
        crop_records.append(
            {
                "species": row.species,
                "file_name": row.file_name,
                "original_path": row.path,
                "crop_path": str(crop_path),
                "method": method,
                "bbox_y0": y0,
                "bbox_y1": y1,
                "bbox_x0": x0,
                "bbox_x1": x1,
                "mask_area_fraction": float(result["mask"].mean()),
            }
        )
    return pd.DataFrame(crop_records)


def extract_embedding(rgb: np.ndarray) -> np.ndarray:
    gray = color.rgb2gray(rgb)
    gray = exposure.equalize_adapthist(gray, clip_limit=0.02)
    hog_vector = feature.hog(
        gray, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True,
    )

    color_features = []
    for channel in range(3):
        hist, _ = np.histogram(rgb[..., channel], bins=16, range=(0, 1), density=False)
        color_features.append(hist.astype(np.float32) / (hist.sum() + 1e-8))

    edges = filters.sobel(gray)
    edge_max = max(float(edges.max()), 1e-6)
    edge_hist, _ = np.histogram(edges, bins=16, range=(0, edge_max), density=False)
    edge_hist = edge_hist.astype(np.float32) / (edge_hist.sum() + 1e-8)

    scalar_features = np.array(
        [gray.mean(), gray.std(), np.quantile(gray, 0.10), np.quantile(gray, 0.90), edges.mean(), edges.std()],
        dtype=np.float32,
    )

    vector = np.concatenate([hog_vector, *color_features, edge_hist, scalar_features])
    return np.nan_to_num(vector.astype(np.float32))


def build_embeddings(crop_catalog: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    vectors = []
    records = []
    for row in crop_catalog.itertuples(index=False):
        crop_rgb = load_rgb(row.crop_path)
        vectors.append(extract_embedding(crop_rgb))
        records.append({"species": row.species, "file_name": row.file_name, "crop_path": row.crop_path})

    x = np.vstack(vectors)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    return pd.DataFrame(records), x_scaled, scaler


def nearest_neighbors(
    embedding_index: pd.DataFrame, x_scaled: np.ndarray, query_index: int, metric: str = "cosine", top_k: int = 5
) -> pd.DataFrame:
    distances = pairwise_distances(x_scaled[[query_index]], x_scaled, metric=metric).ravel()
    ranking = np.argsort(distances)
    ranking = [idx for idx in ranking if idx != query_index][:top_k]
    result = embedding_index.iloc[ranking].copy()
    result.insert(0, "distance", distances[ranking])
    result.insert(0, "query_file", embedding_index.iloc[query_index]["file_name"])
    result.insert(0, "query_species", embedding_index.iloc[query_index]["species"])
    return result


def leave_one_out_report(embedding_index: pd.DataFrame, x_scaled: np.ndarray, metric: str = "cosine") -> pd.DataFrame:
    rows = []
    if len(embedding_index) < 2:
        return pd.DataFrame(rows)

    distances = pairwise_distances(x_scaled, x_scaled, metric=metric)
    np.fill_diagonal(distances, np.inf)
    for idx, row in embedding_index.iterrows():
        nn = int(np.argmin(distances[idx]))
        rows.append(
            {
                "query_species": row.species,
                "query_file": row.file_name,
                "nearest_species": embedding_index.iloc[nn].species,
                "nearest_file": embedding_index.iloc[nn].file_name,
                "distance": float(distances[idx, nn]),
                "same_species": row.species == embedding_index.iloc[nn].species,
            }
        )
    return pd.DataFrame(rows)


def build_species_centroids(embedding_index: pd.DataFrame, x_scaled: np.ndarray) -> tuple[list[str], np.ndarray]:
    species_names = sorted(embedding_index["species"].unique())
    centroids = []
    for species in species_names:
        mask = embedding_index["species"].to_numpy() == species
        centroids.append(x_scaled[mask].mean(axis=0))
    return species_names, np.vstack(centroids)


def predict_species_from_image(
    path: str | Path, scaler: StandardScaler, species_names: list[str], centroids: np.ndarray,
    method: str = "sam", metric: str = "cosine", output_size: int = 160, **crop_kwargs
) -> pd.DataFrame:
    rgb = load_rgb(path)
    crop = crop_pollen(rgb, method=method, output_size=output_size, **crop_kwargs)["crop_resized"]
    vector = extract_embedding(crop)
    vector_scaled = scaler.transform(vector.reshape(1, -1))
    distances = pairwise_distances(vector_scaled, centroids, metric=metric).ravel()
    ranking = np.argsort(distances)
    return pd.DataFrame({"species": np.array(species_names)[ranking], "distance": distances[ranking], "metric": metric})


def generar_vectores_dinov2(input_dir, output_file):
    print("Iniciando motor DINOv2...")
    processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
    model = AutoModel.from_pretrained('facebook/dinov2-base')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    input_path = Path(input_dir)
    embeddings_dict = {}
    procesadas = 0

    with torch.no_grad():
        for file_path in input_path.rglob('*.*'):
            if file_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tif']:
                try:
                    with open(file_path, 'rb') as f:
                        img_bytes = f.read()
                    image = Image.open(sys_io.BytesIO(img_bytes)).convert('RGB')

                    inputs = processor(images=image, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    
                    embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
                    relative_name = str(file_path.relative_to(input_path))
                    embeddings_dict[relative_name] = embedding
                    
                    procesadas += 1
                    if procesadas % 50 == 0:
                        print(f"Extraídos vectores de {procesadas} imágenes...")
                        
                except Exception as e:
                    print(f"Error con {file_path.name}: {e}")

    with open(output_file, 'wb') as f:
        pickle.dump(embeddings_dict, f)
    print(f"¡Vectores guardados en {output_file}!")