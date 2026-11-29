"""Pipeline de consulta: validar -> segmentar (SAM) -> recortar -> embedding (DINOv2) -> Top-K.

Cada paso corresponde a un componente del C4 / diagrama de secuencia:
    Interfaz de usuario  -> load_image / check_sharpness   (validación inicial)
    Preprocesamiento     -> minmax_stretch (dentro de square_crop)
    Segmentación (SAM)   -> segmentar + assess_mask  (respaldo clásico: segmentar_respaldo)
    Extracción de embeddings (DINOv2) -> DinoEmbedder
    Similitud y ranking / Acceso a datos -> pollen_db.ReferenceDB
"""
from __future__ import annotations

import io
import json
import time
from datetime import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from PIL import Image
from skimage import measure, transform

ALLOWED_EXT = {".jpg", ".jpeg", ".png"}   # RNF-15
ALLOWED_FORMATS = {"JPEG", "PNG"}
MIN_SIDE = 256


# ----------------------------------------------------------------- errores
class ErrorConsulta(Exception):
    """Error esperado del flujo. `mensaje` va directo al usuario (RNF-11)."""
    code = "ERROR"

    def __init__(self, mensaje: str, detalle: dict | None = None):
        super().__init__(mensaje)
        self.mensaje = mensaje
        self.detalle = detalle or {}


class FormatoInvalido(ErrorConsulta):
    code = "FORMATO"


class ImagenBorrosa(ErrorConsulta):
    code = "BORROSA"


class SegmentacionFallida(ErrorConsulta):
    code = "SEGMENTACION"


class BaseNoDisponible(ErrorConsulta):
    code = "BASE"


# ----------------------------------------------------------------- configuración
@dataclass
class CropConfig:
    """Parámetros de recorte/embedding. Se guardan en la base para que consulta y
    referencia usen EXACTAMENTE el mismo procesamiento."""
    out_size: int = 224
    apply_mask: bool = True        # quitar fondo (tesis: "solo el grano")
    padding: float = 0.08
    dilate_frac: float = 0.03      # engrosa la máscara para no cortar espinas
    contrast_stretch: bool = True  # Min-Max dinámico (Módulo 2 de la tesis)
    pooling: str = "cls"           # "cls" | "mean" | "cls_mean"
    orientaciones: int = 1         # 1 = tal cual | 4 = rotaciones 0/90/180/270 | 8 = rotaciones + reflejo

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> "CropConfig":
        return cls(**json.loads(text))


@dataclass
class MaskRules:
    """Criterios automáticos de máscara sospechosa. Son PROVISIONALES: calíbralos
    contra tu revisión manual (evaluate.py --detector)."""
    min_area: float = 0.002
    max_area: float = 0.80
    max_border: float = 0.02
    min_solidity: float = 0.70
    max_components: int = 3


# ----------------------------------------------------------------- carga y validación
def load_image(source, name: str | None = None) -> np.ndarray:
    """Devuelve RGB float32 en [0,1] o lanza FormatoInvalido."""
    if isinstance(source, (str, Path)):
        name = name or str(source)
        data = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        data = source.read()
        name = name or getattr(source, "name", None)

    ext = Path(name or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise FormatoInvalido("Formato no admitido. Suba una imagen JPG o PNG.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
        img = img.convert("RGB")
    except Exception:
        raise FormatoInvalido("El archivo está dañado o no es una imagen válida. Suba un JPG o PNG.")
    if fmt not in ALLOWED_FORMATS:
        raise FormatoInvalido("El contenido del archivo no es JPG ni PNG. Suba otra imagen.")
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    if min(rgb.shape[:2]) < MIN_SIDE:
        raise FormatoInvalido(f"La imagen es muy pequeña (mínimo {MIN_SIDE} px por lado). Suba una de mayor resolución.")
    return rgb


def sharpness(rgb: np.ndarray, max_side: int = 1024) -> float:
    """Varianza del Laplaciano sobre la imagen reducida (más alto = más nítida)."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        rgb = transform.resize(rgb, (int(h * scale), int(w * scale)), anti_aliasing=True)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return float(ndi.laplace(gray).var())


def check_sharpness(rgb: np.ndarray, threshold: float | None) -> float:
    s = sharpness(rgb)
    if threshold is not None and s < threshold:
        raise ImagenBorrosa("La imagen está borrosa. Suba una fotografía más nítida (enfoque el grano) en JPG o PNG.",
                            {"sharpness": s, "threshold": threshold})
    return s


# ----------------------------------------------------------------- máscara
def mask_metrics(mask: np.ndarray, max_side: int = 512) -> dict:
    h, w = mask.shape
    scale = min(1.0, max_side / max(h, w))
    m = mask
    if scale < 1.0:
        m = transform.resize(mask.astype(np.float32), (int(h * scale), int(w * scale)), order=0) > 0.5
    area = float(m.mean())
    band = max(2, int(min(m.shape) * 0.02))
    border = float(np.concatenate([m[:band].ravel(), m[-band:].ravel(), m[:, :band].ravel(), m[:, -band:].ravel()]).mean())
    labels = measure.label(m)
    n_comp = int(labels.max())
    solidity = 0.0
    if n_comp:
        big = max(measure.regionprops(labels), key=lambda r: r.area)
        solidity = float(big.area / big.area_convex) if big.area_convex > 0 else 0.0
    return {"mask_area": area, "mask_border": border, "mask_solidity": solidity, "mask_components": n_comp}


def assess_mask(mask: np.ndarray, rules: MaskRules | None = None) -> tuple[bool, str, dict]:
    rules = rules or MaskRules()
    m = mask_metrics(mask)
    if m["mask_area"] < rules.min_area:
        return False, "máscara vacía o demasiado pequeña", m
    if m["mask_area"] > rules.max_area:
        return False, "la máscara cubre casi toda la imagen", m
    if m["mask_border"] > rules.max_border:
        return False, "la máscara toca el borde de la imagen", m
    if m["mask_solidity"] < rules.min_solidity:
        return False, "forma de la máscara muy irregular", m
    if m["mask_components"] > rules.max_components:
        return False, "la máscara tiene demasiados fragmentos", m
    return True, "", m


# ----------------------------------------------------------------- recorte
def minmax_stretch(img: np.ndarray, valid: np.ndarray | None = None, p=(1, 99)) -> np.ndarray:
    """Estiramiento de contraste Min-Max (percentiles) sobre la luminancia."""
    gray = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ref = gray[valid] if valid is not None and valid.any() else gray.ravel()
    lo, hi = np.percentile(ref, p)
    if hi - lo < 1e-6:
        return img
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def square_crop(rgb: np.ndarray, mask: np.ndarray, cfg: CropConfig | None = None) -> np.ndarray:
    """Recorte CUADRADO (sin deformar) centrado en el grano, con fondo removido si cfg.apply_mask."""
    cfg = cfg or CropConfig()
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise SegmentacionFallida("No se detectó ningún grano en la imagen. Suba otra fotografía.")
    h, w = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    half = side // 2 + int(side * cfg.padding)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ya, xa = cy - half, cx - half
    size = 2 * half

    outside = rgb[~mask]
    bg = np.median(outside[:: max(1, len(outside) // 20000)], axis=0) if len(outside) else np.ones(3, np.float32)

    canvas = np.empty((size, size, 3), dtype=np.float32)
    canvas[:] = bg
    mcanvas = np.zeros((size, size), dtype=bool)
    sy0, sy1 = max(ya, 0), min(ya + size, h)
    sx0, sx1 = max(xa, 0), min(xa + size, w)
    canvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa] = rgb[sy0:sy1, sx0:sx1]
    mcanvas[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa] = mask[sy0:sy1, sx0:sx1]

    n = cfg.out_size
    img = np.clip(transform.resize(canvas, (n, n), anti_aliasing=True), 0, 1).astype(np.float32)
    m = transform.resize(mcanvas.astype(np.float32), (n, n), order=1) > 0.5

    if cfg.apply_mask:
        r = max(1, int(round(n * cfg.dilate_frac)))
        m = ndi.distance_transform_edt(~m) <= r
        img = np.where(m[..., None], img, bg.astype(np.float32))
    if cfg.contrast_stretch:
        img = minmax_stretch(img, m if cfg.apply_mask else None)
    return img.astype(np.float32)


# ----------------------------------------------------------------- modelos
def segmentar(rgb: np.ndarray, sam_checkpoint: str | Path | None = None) -> np.ndarray:
    """Usa tu sam_segmentation (heurística Multi-Otsu + SAM ViT-B) sin modificarla."""
    from pollen_tools import init_sam, sam_segmentation
    init_sam(checkpoint_path=sam_checkpoint)
    return sam_segmentation(rgb).astype(bool)


def segmentar_respaldo(rgb: np.ndarray, max_side: int = 768) -> np.ndarray:
    """Segmentación CLÁSICA de respaldo, usada solo si la máscara de SAM no pasa assess_mask.

    El informe (3.6.4) indica que las imágenes con segmentación deficiente se procesan con el
    preprocesamiento clásico de respaldo, porque la efectividad de SAM puede caer en imágenes
    científicas distintas a las de su entrenamiento [31]. Aquí: binarización por umbral con el método
    de Otsu sobre la luminancia [35, 36], elección de la polaridad (grano claro u oscuro) que no toca
    el borde, componente conexa más central, relleno de huecos y apertura morfológica.
    """
    from skimage import filters, morphology
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = rgb if scale == 1.0 else transform.resize(rgb, (int(h * scale), int(w * scale)), anti_aliasing=True)
    gray = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gray = ndi.gaussian_filter(gray, 1.5)
    t = filters.threshold_otsu(gray)
    best, best_score = np.zeros(gray.shape, bool), np.inf
    cy, cx = gray.shape[0] / 2, gray.shape[1] / 2
    for cand in (gray < t, gray > t):
        cand = ndi.binary_opening(cand, structure=morphology.disk(2))
        lab = measure.label(cand)
        if lab.max() == 0:
            continue
        regs = [r for r in measure.regionprops(lab) if r.area > 0.002 * cand.size]
        if not regs:
            continue
        r = min(regs, key=lambda r: (r.centroid[0] - cy) ** 2 + (r.centroid[1] - cx) ** 2)
        m = ndi.binary_fill_holes(lab == r.label)
        mm = mask_metrics(m)
        score = mm["mask_border"] * 10 + abs(mm["mask_area"] - 0.2)
        if score < best_score:
            best, best_score = m, score
    if scale < 1.0:
        best = transform.resize(best.astype(np.float32), (h, w), order=0) > 0.5
    return best


def _entrada(out_size: int) -> int:
    """Resolución de entrada de DINOv2: la del recorte si es múltiplo de 14 (224, 448), si no 224 [41]."""
    return out_size if out_size % 14 == 0 else 224


def orientaciones_crop(crop: np.ndarray, n: int = 8) -> list[np.ndarray]:
    """Las n orientaciones del recorte: rotaciones de 0°, 90°, 180°, 270° (n=4) y sus reflejos (n=8).

    Promediar el embedding sobre este conjunto da un descriptor que NO cambia si el grano se gira
    múltiplos de 90° o se refleja, porque cualquiera de esas transformaciones solo reordena el conjunto.
    Motivo: la invariancia a la rotación es crucial en la recuperación de imágenes de microscopía [13].
    El promedio sobre orientaciones es decisión de los autores (DECISIONES.md, D12).
    """
    if n not in (1, 4, 8):
        raise ValueError("orientaciones debe ser 1, 4 u 8")
    rots = [np.rot90(crop, k, axes=(0, 1)) for k in range(4 if n > 1 else 1)]
    if n == 8:
        rots += [r[:, ::-1] for r in rots]
    return [np.ascontiguousarray(r) for r in rots]


class DinoEmbedder:
    """DINOv2 cargado UNA sola vez. Si `local_dir` existe se usa sin internet (RNF-08).

    orientaciones > 1: el vector es el promedio de las orientaciones del recorte (orientaciones_crop),
    calculadas en un solo lote para que el costo extra en CPU sea menor."""

    def __init__(self, model_name="facebook/dinov2-base", local_dir=None, pooling="cls", device=None, input_size=224,
                 orientaciones: int = 1):
        import torch
        from transformers import AutoModel
        local = local_dir is not None and Path(local_dir).exists()
        self.model = AutoModel.from_pretrained(str(local_dir) if local else model_name, local_files_only=local)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        self.pooling, self.input_size, self._torch = pooling, input_size, torch
        self.orientaciones = orientaciones
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def embed_orientaciones(self, crop: np.ndarray, n: int = 8) -> np.ndarray:
        """Matriz (n, d): un vector por orientación, en el orden de orientaciones_crop."""
        k = self.input_size
        if crop.shape[:2] != (k, k):
            crop = np.clip(transform.resize(crop, (k, k), anti_aliasing=True), 0, 1).astype(np.float32)
        x = np.stack([((c - self._mean) / self._std).transpose(2, 0, 1) for c in orientaciones_crop(crop, n)])
        x = self._torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
        with self._torch.no_grad():
            h = self.model(pixel_values=x).last_hidden_state
        cls, mean = h[:, 0], h[:, 1:].mean(1)
        v = {"cls": cls, "mean": mean, "cls_mean": self._torch.cat([cls, mean], 1)}[self.pooling]
        return v.cpu().numpy().astype(np.float32)

    def embed(self, crop: np.ndarray) -> np.ndarray:
        return self.embed_orientaciones(crop, self.orientaciones).mean(axis=0)


def guardar_modelo_local(dest: str | Path, model_name="facebook/dinov2-base") -> None:
    """dest p. ej. 'models/dinov2-base' o 'models/dinov2-small'."""
    """Ejecutar UNA vez con internet; después el sistema funciona sin conexión."""
    from transformers import AutoModel
    AutoModel.from_pretrained(model_name).save_pretrained(str(dest))


# ----------------------------------------------------------------- sistema completo
@dataclass
class ResultadoConsulta:
    resultados: pd.DataFrame
    tiempo_s: float
    tiempos: dict = field(default_factory=dict)
    crop: np.ndarray | None = None
    mask: np.ndarray | None = None
    metricas_mascara: dict = field(default_factory=dict)
    nitidez: float = 0.0
    advertencias: list = field(default_factory=list)
    vector: np.ndarray | None = None          # embedding crudo de la consulta (lo usa playground.py)
    metodo_segmentacion: str = "sam"          # "sam" | "respaldo_otsu" | "sam_dudosa"
    ti: str = ""                              # marca de tiempo de inicio (ISO 8601)
    tf: str = ""                              # marca de tiempo de fin


class PollenSystem:
    def __init__(self, db_path, sam_checkpoint, models_dir=None, rules: MaskRules | None = None,
                 respaldo: bool = True):
        self.db_path, self.sam_checkpoint, self.models_dir = Path(db_path), sam_checkpoint, models_dir
        self.rules = rules or MaskRules()
        self.respaldo = respaldo           # usar segmentar_respaldo si SAM falla (informe 3.6.4)
        self.db = None
        self.embedder = None
        self.cfg = CropConfig()

    def cargar(self) -> "PollenSystem":
        """Carga base, DINOv2 y SAM una sola vez (no cuenta en el tiempo de inferencia)."""
        from pollen_db import ReferenceDB
        self.db = ReferenceDB.load(self.db_path)
        self.cfg = self.db.crop_config
        model = self.db.config.get("dino", "facebook/dinov2-base")     # el que se usó al construir la base
        local = Path(self.models_dir) / model.split("/")[-1] if self.models_dir else None
        self.embedder = DinoEmbedder(model_name=model, local_dir=local, pooling=self.cfg.pooling,
                                     orientaciones=self.cfg.orientaciones, input_size=_entrada(self.cfg.out_size))
        from pollen_tools import init_sam
        init_sam(checkpoint_path=self.sam_checkpoint)
        return self

    def consultar(self, source, name: str | None = None, k: int = 5, exclude_rel_path: str | None = None,
                  por_especie: bool = True, strict_mask: bool = True) -> ResultadoConsulta:
        """Consulta completa desde un archivo/bytes. tiempo_s = Tf - Ti (comportamiento temporal [44])."""
        if self.db is None:
            self.cargar()
        ti = datetime.now().isoformat(timespec="milliseconds")
        t0 = time.perf_counter()                                   # Ti
        rgb = load_image(source, name)
        s = check_sharpness(rgb, self.db.blur_threshold)
        t_val = time.perf_counter() - t0
        return self._procesar(rgb, t0, ti, {"validacion": t_val}, s, k, exclude_rel_path, por_especie, strict_mask)

    def consultar_array(self, rgb: np.ndarray, k: int = 5, exclude_rel_path: str | None = None,
                        por_especie: bool = True, strict_mask: bool = True) -> ResultadoConsulta:
        """Mismo flujo que consultar() para una imagen ya cargada (variantes del coeficiente de variación).
        Omite solo la lectura del archivo; segmentación, recorte, embedding y ranking son idénticos."""
        if self.db is None:
            self.cargar()
        ti = datetime.now().isoformat(timespec="milliseconds")
        t0 = time.perf_counter()
        return self._procesar(rgb, t0, ti, {"validacion": 0.0}, sharpness(rgb), k, exclude_rel_path, por_especie,
                              strict_mask)

    def _procesar(self, rgb, t0, ti, t, s, k, exclude_rel_path, por_especie, strict_mask) -> ResultadoConsulta:
        t1 = time.perf_counter()
        mask = segmentar(rgb, self.sam_checkpoint)
        ok, motivo, mm = assess_mask(mask, self.rules)
        metodo = "sam"
        warns = []
        if not ok and self.respaldo:
            m2 = segmentar_respaldo(rgb)
            ok2, motivo2, mm2 = assess_mask(m2, self.rules)
            if ok2:
                mask, ok, mm, metodo = m2, True, mm2, "respaldo_otsu"
                warns.append("El contorno del grano se obtuvo con el método alternativo; revise los candidatos con atención.")
        t["segmentacion"] = time.perf_counter() - t1
        if not ok:
            if strict_mask:
                raise SegmentacionFallida(
                    "No se pudo distinguir el grano del fondo. Suba otra fotografía con un solo grano, centrado y bien enfocado.",
                    {"mask_metrics": mm, "motivo": motivo})
            metodo = "sam_dudosa"
            warns.append(f"Segmentación dudosa: {motivo}")

        t1 = time.perf_counter()
        crop = square_crop(rgb, mask, self.cfg)
        vec = self.embedder.embed(crop)
        t["embedding"] = time.perf_counter() - t1

        t1 = time.perf_counter()
        res = self.db.search(vec, k=k, exclude_rel_path=exclude_rel_path, por_especie=por_especie)
        t["ranking"] = time.perf_counter() - t1

        # Aviso de posible especie no registrada (mundo abierto [27]): solo si evaluate.py validó el umbral.
        if self.db.umbral_pct is not None and len(res) and res.iloc[0]["similitud_pct"] < self.db.umbral_pct:
            warns.append("Ningún candidato se parece mucho a la muestra: la especie podría no estar en la colección de referencia.")
        total = time.perf_counter() - t0                           # Tf - Ti
        tf = datetime.now().isoformat(timespec="milliseconds")
        return ResultadoConsulta(res, total, t, crop, mask, mm, s, warns, vec, metodo, ti, tf)
