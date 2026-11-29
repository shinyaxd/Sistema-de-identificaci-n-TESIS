"""Reúne los resultados de outputs\\resultados\\ en un solo Excel con gráficos (nativos de Excel, editables).

    python exportar_excel.py                    # crea outputs\\resultados_tesis.xlsx

Correr después de evaluate.py (y, si se usaron, --consultas, --cv, --particiones y comparar_variantes.py).
Cada hoja tiene la tabla de datos y su gráfico; en Excel se puede cambiar el estilo, copiar el gráfico
a Word o PowerPoint, o hacer gráficos nuevos con las tablas.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
RES = ROOT / "outputs" / "resultados"
SALIDA = ROOT / "outputs" / "resultados_tesis.xlsx"

AZUL = "1F4E79"
ENC = PatternFill("solid", fgColor=AZUL)
NIVEL = {"species": "Especie", "genus": "Género", "family": "Familia"}


def leer(nombre):
    p = RES / nombre
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    return pd.read_csv(p, encoding="utf-8-sig")


def tabla(ws, df, fila=1, col=1, titulo=None):
    """Escribe df con encabezado azul. Devuelve (fila_encabezado, fila_ultima)."""
    if titulo:
        ws.cell(fila, col, titulo).font = Font(bold=True, size=12, color=AZUL)
        fila += 1
    for j, c in enumerate(df.columns):
        cel = ws.cell(fila, col + j, str(c))
        cel.font, cel.fill = Font(bold=True, color="FFFFFF"), ENC
        cel.alignment = Alignment(horizontal="center", wrap_text=True)
    for i, r in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(r):
            if isinstance(v, float):
                v = round(v, 2)
            ws.cell(fila + i, col + j, None if pd.isna(v) else v)
    for j, c in enumerate(df.columns):
        ancho = max(len(str(c)), *(len(str(x)) for x in df.iloc[:, j].head(50))) if len(df) else len(str(c))
        ws.column_dimensions[get_column_letter(col + j)].width = min(max(ancho + 2, 10), 45)
    return fila, fila + len(df)


def grafico_lineas(ws, titulo, eje_x, eje_y, f0, f1, col_x, cols_y, ancla):
    g = LineChart()
    g.title, g.x_axis.title, g.y_axis.title = titulo, eje_x, eje_y
    g.height, g.width = 8, 16
    g.y_axis.scaling.min, g.y_axis.scaling.max = 0, 100
    for c in cols_y:
        g.add_data(Reference(ws, min_col=c, min_row=f0, max_row=f1), titles_from_data=True)
    g.set_categories(Reference(ws, min_col=col_x, min_row=f0 + 1, max_row=f1))
    for s in g.series:
        s.marker.symbol = "circle"
    ws.add_chart(g, ancla)


def grafico_barras(ws, titulo, eje_x, eje_y, f0, f1, col_x, cols_y, ancla, horizontal=False, maximo=None):
    g = BarChart()
    g.type = "bar" if horizontal else "col"
    g.title, g.x_axis.title, g.y_axis.title = titulo, eje_x, eje_y
    g.height, g.width = 8, 16
    if len(list(cols_y)) == 1:
        g.legend = None
    if maximo:
        g.y_axis.scaling.min, g.y_axis.scaling.max = 0, maximo
    for c in cols_y:
        g.add_data(Reference(ws, min_col=c, min_row=f0, max_row=f1), titles_from_data=True)
    g.set_categories(Reference(ws, min_col=col_x, min_row=f0 + 1, max_row=f1))
    ws.add_chart(g, ancla)


def hoja_resumen(wb, top, ciego, comp, cv, rec):
    ws = wb.active
    ws.title = "Resumen"
    ws["A1"] = "Resultados de la validación del sistema"
    ws["A1"].font = Font(bold=True, size=14, color=AZUL)
    filas = []

    def val(df, nivel, k, col="top_k_evaluables_%"):
        if df is None:
            return None
        d = df[(df["nivel"] == nivel) & (df["K"] == k)]
        return round(float(d[col].iloc[0]), 2) if len(d) else None

    for nivel in ("species", "genus"):
        for k in (1, 5, 10, 20):
            filas.append([f"Exactitud Top-{k} ({NIVEL[nivel].lower()}), leave-one-out", val(top, nivel, k), "%"])
    filas.append(["Exactitud Top-5 (especie), prueba ciega", val(ciego, "species", 5), "%"])
    if rec is not None:
        r = rec[(rec["nivel"] == "species") & (rec["K"] == 5)]
        if len(r):
            filas.append(["mAP@5 (especie)", round(float(r["mAP@K_%"].iloc[0]), 2), "%"])
            filas.append(["P@NR (especie)", round(float(r["P@NR_%"].iloc[0]), 2), "%"])
    if comp:
        filas += [["Completion rate", round(comp["completion_rate_%"], 2), "%"],
                  ["Tiempo de inferencia medio", round(comp["tiempo_medio_s"], 2), "s"],
                  ["Tiempo de inferencia, desviación estándar", round(comp["tiempo_de_s"], 2), "s"],
                  ["Consultas en 5 s o menos", round(comp["consultas_<=5s_%"], 2), "%"]]
    if cv is not None:
        filas += [["Coeficiente de variación del ranking, media", round(cv["CV_%"].mean(), 2), "%"],
                  ["Coeficiente de variación del ranking, mediana", round(cv["CV_%"].median(), 2), "%"]]
    tabla(ws, pd.DataFrame(filas, columns=["Indicador", "Valor", "Unidad"]), fila=3)
    ws.column_dimensions["A"].width = 50


def main():
    import argparse
    global RES, SALIDA
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default=str(RES))
    ap.add_argument("--salida", default=str(SALIDA))
    a = ap.parse_args()
    RES, SALIDA = Path(a.resultados), Path(a.salida)
    top, ciego = leer("topk_loo.csv"), leer("topk_ciego.csv")
    if top is None:
        print("No se encontró outputs\\resultados\\topk_loo.csv. Ejecute primero: python evaluate.py")
        return
    rec, comp, cv = leer("recuperacion_loo.csv"), leer("completion_tiempo.json"), leer("cv_ranking.csv")
    cvv, part, cos = leer("cv_ranking_variantes.csv"), leer("particiones_resumen.csv"), leer("similitud_coseno.csv")
    comp_var = RES.parent / "comparacion_variantes.csv"

    wb = Workbook()
    hoja_resumen(wb, top, ciego, comp, cv, rec)

    # --- Top-k: una columna por nivel y esquema
    ws = wb.create_sheet("Exactitud Top-k")
    piv = top.pivot(index="K", columns="nivel", values="top_k_evaluables_%")
    piv.columns = [f"{NIVEL.get(c, c)} (leave-one-out)" for c in piv.columns]
    if ciego is not None:
        pc = ciego.pivot(index="K", columns="nivel", values="top_k_evaluables_%")
        pc.columns = [f"{NIVEL.get(c, c)} (prueba ciega)" for c in pc.columns]
        piv = piv.join(pc)
    piv = piv.reset_index()
    f0, f1 = tabla(ws, piv, titulo="Exactitud Top-k (% de consultas evaluables)")
    grafico_lineas(ws, "Exactitud Top-k", "K (número de candidatos)", "% de aciertos", f0, f1, 1,
                   range(2, piv.shape[1] + 1), "H2")
    tabla(ws, top.assign(nivel=top["nivel"].map(NIVEL)), fila=f1 + 3, titulo="Detalle leave-one-out")

    # --- calidad del ranking
    if rec is not None:
        ws = wb.create_sheet("Calidad del ranking")
        tabla(ws, rec.assign(nivel=rec["nivel"].map(NIVEL)), titulo="P@K, mAP@K y P@NR (leave-one-out, imagen a imagen)")

    # --- tiempo
    if comp:
        ws = wb.create_sheet("Tiempo y completion")
        nombres = {"t_validacion": "Validación de la imagen", "t_segmentacion": "Aislamiento del grano",
                   "t_embedding": "Descripción visual", "t_ranking": "Búsqueda y ranking"}
        et = pd.DataFrame([{"Etapa": nombres.get(k, k), "Segundos": v}
                           for k, v in comp["tiempo_medio_por_etapa_s"].items()])
        f0, f1 = tabla(ws, et, titulo="Tiempo medio por etapa (s)")
        grafico_barras(ws, "Tiempo medio por etapa", "Etapa", "Segundos", f0, f1, 1, [2], "E2")
        gen = pd.DataFrame([(k, v) for k, v in comp.items() if not isinstance(v, dict)], columns=["Medida", "Valor"])
        tabla(ws, gen, fila=f1 + 3, titulo="Completion rate y tiempo total")
        reg = RES / "registro_ejecucion.csv"
        if reg.exists():
            t = pd.read_csv(reg, encoding="utf-8-sig")["tiempo_s"].dropna()
            bins = pd.cut(t, bins=[0, 5, 6, 7, 8, 9, 10, 100], right=True,
                          labels=["≤5", "5-6", "6-7", "7-8", "8-9", "9-10", ">10"])
            h = bins.value_counts().sort_index().reset_index()
            h.columns = ["Segundos", "Consultas"]
            f0, f1 = tabla(ws, h, fila=f1 + len(gen) + 6, titulo="Distribución del tiempo por consulta")
            grafico_barras(ws, "Tiempo por consulta", "Segundos", "Nº de consultas", f0, f1, 1, [2], f"E{f0}")

    # --- CV
    if cv is not None:
        ws = wb.create_sheet("Coef. de variación")
        d = cv[["rel_path", "species", "CV_%", "rango_original", "variantes_fallidas"]].sort_values("CV_%")
        d = d.reset_index(drop=True)
        d.insert(0, "imagen", range(1, len(d) + 1))
        f0, f1 = tabla(ws, d, titulo="CV del ranking por imagen (9 variantes)")
        grafico_barras(ws, "Coeficiente de variación por imagen", "Imagen", "CV (%)", f0, f1, 1, [4], "H2")
        if cvv is not None:
            pv = cvv.dropna(subset=["rango"]).groupby("variante")["rango"].agg(["mean", "median"]).round(2)
            orden = [n for n in ["original", "rot90", "rot180", "rot270", "reflejo_h", "brillo-10", "brillo+10",
                                 "contraste-10", "contraste+10"] if n in pv.index]
            pv = pv.loc[orden].reset_index().rename(columns={"variante": "Variante", "mean": "Posición media",
                                                            "median": "Posición mediana"})
            f0b, f1b = tabla(ws, pv, fila=f1 + 3, titulo="Posición de la especie correcta según la modificación")
            grafico_barras(ws, "Posición media por modificación", "Modificación", "Posición", f0b, f1b, 1, [2], f"H{f0b}")

    # --- particiones
    if part is not None:
        ws = wb.create_sheet("Particiones")
        f0, f1 = tabla(ws, part, titulo="Particiones aleatorias repetidas")
        cols = [c for c in part.columns if c.endswith("top5_%") or c.endswith("top20_%")]
        resumen = pd.DataFrame({"Indicador": cols, "Media": [part[c].mean() for c in cols],
                                "DE": [part[c].std(ddof=1) for c in cols]})
        tabla(ws, resumen, fila=f1 + 3, titulo="Media y desviación estándar")
        idx = [list(part.columns).index(c) + 1 for c in cols]
        grafico_lineas(ws, "Exactitud por partición", "Partición", "% de aciertos", f0, f1, 1, idx,
                       f"A{f1 + len(resumen) + 7}")

    # --- similitud coseno
    if cos is not None:
        ws = wb.create_sheet("Similitud")
        f0, f1 = tabla(ws, cos, titulo="Similitud coseno de los candidatos (leave-one-out)")
        grafico_barras(ws, "Similitud media por posición", "Grupo", "Similitud (%)", f0, f1, 1,
                       [list(cos.columns).index("similitud_pct_media") + 1], "J2", maximo=100)

    # --- variantes
    if comp_var.exists():
        ws = wb.create_sheet("Variantes probadas")
        tabla(ws, pd.read_csv(comp_var, encoding="utf-8-sig"), titulo="Comparación de variantes (desarrollo)")

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SALIDA)
    print(f"Listo: {SALIDA}  ({len(wb.sheetnames)} hojas: {', '.join(wb.sheetnames)})")


if __name__ == "__main__":
    main()
