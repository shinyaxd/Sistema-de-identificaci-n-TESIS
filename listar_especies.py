
import argparse
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pollen_eval as ev                                  # noqa: E402
from pollen_pipeline import ALLOWED_EXT                   # noqa: E402


def vista(nombre: str) -> str:
    n = str(nombre).lower()
    if "ecuatorial" in n:
        return "Ecuatorial"
    if "polar" in n:
        return "Polar"
    return "No indicada"


def tabla_imagenes(rutas, taxonomia=None) -> pd.DataFrame:
    df = pd.DataFrame({"ruta_relativa": [str(r).replace("\\", "/") for r in rutas]})
    df["carpeta"] = df["ruta_relativa"].str.split("/").str[0]
    df["archivo"] = df["ruta_relativa"].str.split("/").str[-1]
    meta = ev.agregar_taxonomia(pd.DataFrame({"species": df["carpeta"]}), taxonomia)
    df["especie"] = df["carpeta"].map(ev.nombre_limpio)
    df["genero"] = meta["genus"].to_numpy()
    df["familia"] = meta["family"].fillna("").to_numpy() if "family" in meta else ""
    df["vista"] = df["archivo"].map(vista)
    return df[["especie", "genero", "familia", "vista", "carpeta", "archivo", "ruta_relativa"]]


def resumir(img: pd.DataFrame, notas: pd.DataFrame | None = None) -> dict:
    vistas = pd.crosstab(img["carpeta"], img["vista"]).reindex(columns=["Polar", "Ecuatorial", "No indicada"],
                                                                fill_value=0)
    esp = (img.groupby("carpeta").agg(especie=("especie", "first"), genero=("genero", "first"),
                                      familia=("familia", "first"), imagenes=("archivo", "size"))
           .join(vistas).reset_index().rename(columns={"carpeta": "nombre_en_carpeta"}))
    esp = esp[["especie", "nombre_en_carpeta", "genero", "familia", "imagenes", "Polar", "Ecuatorial", "No indicada"]]
    esp = esp.sort_values(["genero", "especie"]).reset_index(drop=True)

    gen = (esp.groupby("genero").agg(familia=("familia", "first"), especies=("especie", "size"),
                                     imagenes=("imagenes", "sum"),
                                     lista_de_especies=("especie", lambda s: "; ".join(sorted(s))))
           .reset_index().sort_values(["imagenes", "genero"], ascending=[False, True]))
    if notas is not None and len(notas):
        gen = gen.merge(notas, left_on="genero", right_on="genus", how="left").drop(columns="genus")
        gen["nota"] = gen["nota"].fillna("")

    con_fam = esp[esp["familia"] != ""]
    fam = (con_fam.groupby("familia").agg(generos=("genero", "nunique"), especies=("especie", "size"),
                                          imagenes=("imagenes", "sum"))
           .reset_index().sort_values(["imagenes", "familia"], ascending=[False, True]))

    n_img = esp["imagenes"]
    res = pd.DataFrame([
        ("Imágenes", len(img)),
        ("Especies (carpetas)", len(esp)),
        ("Géneros", esp["genero"].nunique()),
        ("Familias asignadas", len(fam)),
        ("Especies sin familia asignada", int((esp["familia"] == "").sum())),
        ("Especies con 1 imagen", int((n_img == 1).sum())),
        ("Especies con 2 imágenes", int((n_img == 2).sum())),
        ("Especies con 3 o más imágenes", int((n_img >= 3).sum())),
        ("Géneros con una sola especie", int((gen["especies"] == 1).sum())),
        ("Imágenes con vista polar", int((img["vista"] == "Polar").sum())),
        ("Imágenes con vista ecuatorial", int((img["vista"] == "Ecuatorial").sum())),
        ("Imágenes sin vista indicada", int((img["vista"] == "No indicada").sum())),
    ], columns=["indicador", "valor"])
    return {"Resumen": res, "Especies": esp, "Géneros": gen, "Familias": fam,
            "Imágenes": img.sort_values(["genero", "especie", "archivo"])}


def guardar_excel(hojas: dict, salida: Path, fuente_familias: str):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    salida.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(salida, engine="openpyxl") as xw:
        for nombre, df in hojas.items():
            df.to_excel(xw, sheet_name=nombre, index=False)
            ws = xw.sheets[nombre]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="1F4E79")
                c.alignment = Alignment(vertical="center", wrap_text=True)
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for j, col in enumerate(df.columns, start=1):
                largo = max([len(str(col))] + [len(str(v)) for v in df[col].head(500)])
                ws.column_dimensions[get_column_letter(j)].width = min(max(10, largo + 2), 60)
            if nombre in ("Especies", "Imágenes"):
                for fila in ws.iter_rows(min_row=2, max_col=1):
                    fila[0].font = Font(italic=True)
        ws = xw.sheets["Resumen"]
        ws.cell(row=len(hojas["Resumen"]) + 3, column=1, value=f"Familias tomadas de: {fuente_familias}")


def main():
    ap = argparse.ArgumentParser(description="Excel con las especies y géneros de la carpeta de referencia")
    ap.add_argument("--data", default=str(Path("data") / "referencia"))
    ap.add_argument("--taxonomia", default=str(Path("data") / "taxonomia.csv"))
    ap.add_argument("--out", default=str(Path("outputs") / "especies_y_generos.xlsx"))
    a = ap.parse_args()

    data = Path(a.data)
    if not data.is_dir():
        sys.exit(f"No se encontró la carpeta {data.resolve()}")
    rutas = sorted(p.relative_to(data).as_posix() for p in data.rglob("*")
                   if p.is_file() and p.suffix.lower() in ALLOWED_EXT)
    if not rutas:
        sys.exit(f"No hay imágenes JPG/PNG en {data.resolve()}")

    tax = Path(a.taxonomia)
    if not tax.exists():
        tax = ROOT / "data" / "taxonomia_borrador.csv"
    tax = tax if tax.exists() else None
    notas = None
    if tax is not None:
        t = pd.read_csv(tax)
        if {"genus", "nota"} <= set(t.columns):
            notas = t[["genus", "nota"]]

    hojas = resumir(tabla_imagenes(rutas, tax), notas)
    fuente = tax.name + (" (BORRADOR: pendiente de validación del especialista)" if "borrador" in tax.name else "") \
        if tax else "ninguna (agregue data\\taxonomia.csv)"
    guardar_excel(hojas, Path(a.out), fuente)

    r = hojas["Resumen"].set_index("indicador")["valor"]
    print(f"{r['Imágenes']} imágenes · {r['Especies (carpetas)']} especies · {r['Géneros']} géneros · "
          f"{r['Familias asignadas']} familias")
    print(f"Familias tomadas de: {fuente}")
    print(f"Excel guardado en: {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()