"""Pruebas de las métricas con casos calculados a mano.  Ejecutar:  python tests\\test_metricas.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pollen_eval as ev  # noqa: E402


def _caso():
    # 5 imágenes en 2D. Especie A: 0,1,2 ; especie B: 3,4. Vectores unitarios con ángulos conocidos.
    ang = np.deg2rad([0, 10, 100, 20, 95])
    X = np.c_[np.cos(ang), np.sin(ang)]
    meta = pd.DataFrame({"species": ["A", "A", "A", "B", "B"], "family": [None] * 5,
                         "rel_path": [f"i{i}.jpg" for i in range(5)]})
    return meta, X


def test_recuperacion():
    meta, X = _caso()
    res, det = ev.retrieval_metrics(meta, X, ks=(1, 2, 3))
    d = det.set_index("idx")
    # consulta 0 (A, 0°): orden por coseno -> 1(10°,A) 3(20°,B) 4(95°,B) 2(100°,A); R=2
    assert d.at[0, "R"] == 2
    assert np.isclose(d.at[0, "P@1"], 1.0)
    assert np.isclose(d.at[0, "P@2"], 0.5)
    assert np.isclose(d.at[0, "P@NR"], 0.5)                  # de las 2 primeras, 1 relevante
    assert np.isclose(d.at[0, "AP@3"], (1 / 1) / 2)          # solo la posición 1 es relevante en top-3
    # consulta 2 (A, 100°): orden -> 4(95°,B) 3(20°,B) 1(10°,A) 0(0°,A); R=2
    assert np.isclose(d.at[2, "P@1"], 0.0)
    assert np.isclose(d.at[2, "AP@3"], (1 / 3) / 2)          # acierto en posición 3: P@3 = 1/3
    # consulta 3 (B, 20°): orden -> 1(A) 0(A) 4(B) 2(A); R=1
    assert np.isclose(d.at[3, "P@NR"], 0.0)
    assert np.isclose(d.at[3, "AP@3"], 1 / 3)


def test_topk_y_coseno():
    meta, X = _caso()
    t = ev.topk_accuracy(meta, X, ks=(1, 2)).set_index("K")
    # Top-1 por especie: q0 A ok, q1 A ok, q2 B no, q3 A no, q4 A(100°) no -> 2/5
    assert np.isclose(t.at[1, "top_k_todas_%"], 40.0)
    cs = ev.cosine_summary(meta, X, k=2).set_index("grupo")
    assert cs.at["top1_acierto", "n"] == 2 and cs.at["top1_fallo", "n"] == 3


def test_perturbaciones():
    rgb = np.random.default_rng(0).random((40, 60, 3)).astype(np.float32)
    nombres = [n for n, _ in ev.PERTURBACIONES]
    assert nombres.count("original") == 1 and len(set(nombres)) == len(nombres) == 9
    assert np.array_equal(ev.perturb(rgb), rgb)
    assert ev.perturb(rgb, rot=1).shape == (60, 40, 3)
    assert np.array_equal(ev.perturb(ev.perturb(rgb, rot=2), rot=2), rgb)
    assert np.array_equal(ev.perturb(rgb, flip=True)[:, 0], rgb[:, -1])
    c = ev.perturb(rgb, contraste=1.1)
    assert c.min() >= 0 and c.max() <= 1


def test_cv():
    assert ev.coef_variation([1, 1, 1, 1]) == 0
    assert np.isclose(ev.coef_variation([1, 3, None]), np.std([1, 3], ddof=1) / 2 * 100)
    assert np.isnan(ev.coef_variation([None, 2]))


def test_orientaciones_invariantes():
    from pollen_pipeline import orientaciones_crop
    rng = np.random.default_rng(1)
    crop = rng.random((16, 16, 3)).astype(np.float32)
    W = rng.normal(size=(16 * 16 * 3, 5))                     # "embedding" lineal cualquiera, NO invariante
    emb = lambda c, n: np.mean([v.ravel() @ W for v in orientaciones_crop(c, n)], axis=0)
    girado = np.rot90(crop, 1, axes=(0, 1))
    reflejado = crop[:, ::-1]
    assert not np.allclose(crop.ravel() @ W, girado.ravel() @ W)          # sin promediar, cambia
    assert np.allclose(emb(crop, 4), emb(girado, 4))                      # 4 orientaciones: invariante al giro
    assert np.allclose(emb(crop, 8), emb(reflejado, 8))                   # 8: también al reflejo
    assert len(orientaciones_crop(crop, 1)) == 1 and np.array_equal(orientaciones_crop(crop, 1)[0], crop)


def test_genero_y_familia(tmp=Path(__file__).resolve().parent / "_tax_tmp.csv"):
    assert ev.genero("Abutilon mollissimum") == "Abutilon"
    assert ev.genero("Sapindus\xa0saponaria") == "Sapindus"
    meta = pd.DataFrame({"species": ["Abutilon mollissimum", "Sida rhombifolia", "Alnus acuminata"]})
    pd.DataFrame({"genus": ["Abutilon", "Sida"], "family": ["Malvaceae", "Malvaceae"]}).to_csv(tmp, index=False)
    try:
        m = ev.agregar_taxonomia(meta, tmp)
    finally:
        tmp.unlink()
    assert m["genus"].tolist() == ["Abutilon", "Sida", "Alnus"]
    assert m["family"].tolist()[:2] == ["Malvaceae", "Malvaceae"] and pd.isna(m["family"].iloc[2])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("OK", name)
