#!/usr/bin/env python3
"""
Cuantos granos salieron por el orificio en una simulacion y cuantas veces, en
promedio, paso el material por el silo (granos salidos / granos en el silo),
en total y por tipo de grano. Sirve para la seccion de segregacion del SM
("During this simulation N grains have flown through the orifice, i.e. the
material has passed M times through the silo").

flx.dat tiene una linea por grano que sale: 'grainDesc type time
totalType_1 ... Total' (totales acumulados); se usa la ultima linea. La
cantidad de granos de cada tipo sale de params.in.

Uso:
  # una o varias carpetas de simulacion
  python3 analysis/utils/pasadas_por_silo.py /ruta/a/la/simulacion
  # o buscarlas en master_sim_index.csv (ej. disco grande + cuadrado chico, chi = 0.1, R_a = 0.1)
  python3 analysis/utils/pasadas_por_silo.py --sistema Disco-Cuad --chi 0.1 --area_ratio 0.1

  # que hay en el indice (sistema, chi, R_a, carpeta y si existe en esta PC)
  python3 analysis/utils/pasadas_por_silo.py --listar
  python3 analysis/utils/pasadas_por_silo.py --listar --sistema Disco-Cuad

  # si los datos se movieron: reemplazar el comienzo de las rutas del indice
  python3 analysis/utils/pasadas_por_silo.py --sistema Disco-Cuad --chi 0.1 \
      --prefijo_viejo /home/juli/work/lab/project/sim-binary-shapes-2d/datos_simulaciones \
      --prefijo_nuevo /ruta/nueva/datos_simulaciones
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rutas  # noqa: E402


def granos_params(path):
    """[(N, radio, nLados), ...] de params.in, en el orden de tipo."""
    tipos, leer = [], 0
    with open(os.path.join(path, 'params.in'), errors='ignore') as f:
        for linea in f:
            linea = linea.split('#')[0].strip()
            if not linea:
                continue
            if linea.startswith('noTipoGranos:'):
                leer = int(linea.split(':')[1])
                continue
            if leer > 0:
                p = linea.split()
                tipos.append((int(p[0]), float(p[1]), int(p[2])))
                leer -= 1
    return tipos


def buscar_flx(path):
    cand = [os.path.join(path, 'flx.dat')]
    cand += [os.path.join(path, d, 'flx.dat') for d in sorted(os.listdir(path)) if d.startswith('frames_')]
    return next((c for c in cand if os.path.exists(c)), None)


def ultima_linea(fpath):
    with open(fpath, 'rb') as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        buf = b''
        while pos > 0:
            paso = min(65536, pos)
            pos -= paso
            f.seek(pos)
            buf = f.read(paso) + buf
            lineas = [l for l in buf.splitlines() if l.strip() and not l.startswith(b'#')]
            if len(lineas) >= 2 or pos == 0:
                return lineas[-1].decode() if lineas else None
    return None


def analizar(path):
    tipos = granos_params(path)
    flx = buscar_flx(path)
    if flx is None:
        print(f"[!] {path}: no hay flx.dat")
        return None
    ult = ultima_linea(flx)
    if ult is None:
        print(f"[!] {flx}: sin datos")
        return None
    p = ult.split()
    t_fin = float(p[2])
    tot_tipo = [int(float(v)) for v in p[3:3 + len(tipos)]]
    total = int(float(p[3 + len(tipos)])) if len(p) > 3 + len(tipos) else sum(tot_tipo)
    n_silo = sum(n for n, _, _ in tipos)
    print(f"\n{path}")
    print(f"  tiempo simulado hasta el ultimo grano: {t_fin:.0f} s")
    for i, ((n, r, lados), salidos) in enumerate(zip(tipos, tot_tipo)):
        forma = 'disco' if lados == 1 else f'{lados} lados'
        print(f"  tipo {i} ({forma}, r = {r:g}): {n} granos en el silo, {salidos} salieron "
              f"-> {salidos / n:.1f} pasadas")
    print(f"  TOTAL: {n_silo} granos en el silo, {total} salieron -> {total / n_silo:.1f} pasadas en promedio")
    return dict(path=path, t_fin=t_fin, n_silo=n_silo, salidos=total, pasadas=total / n_silo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('carpetas', nargs='*', help='carpetas de simulacion (con params.in y flx.dat)')
    ap.add_argument('--index', default=rutas.MASTER_INDEX)
    ap.add_argument('--sistema', default=None, help='system_type del indice (ej. Disco-Cuad)')
    ap.add_argument('--chi', type=float, default=None)
    ap.add_argument('--area_ratio', type=float, default=None)
    ap.add_argument('--listar', action='store_true',
                    help='solo muestra las simulaciones del indice que cumplen los filtros y si su carpeta existe')
    ap.add_argument('--prefijo_viejo', default=None, help='comienzo de las rutas del indice a reemplazar')
    ap.add_argument('--prefijo_nuevo', default=None, help='comienzo nuevo')
    args = ap.parse_args()

    carpetas = list(args.carpetas)
    if args.sistema or args.listar:
        idx = pd.read_csv(args.index)
        if args.prefijo_viejo and args.prefijo_nuevo:
            idx['path'] = idx['path'].astype(str).str.replace(args.prefijo_viejo, args.prefijo_nuevo, n=1, regex=False)
        sel = idx[idx['system_type'] == args.sistema] if args.sistema else idx
        if args.chi is not None:
            sel = sel[np.isclose(sel['chi'].astype(float), args.chi)]
        if args.area_ratio is not None:
            sel = sel[np.isclose(sel['area_ratio_nominal'].astype(float), args.area_ratio, atol=0.02)]
        if args.listar:
            if not args.sistema:
                print("Simulaciones por sistema:")
                print(idx['system_type'].value_counts().to_string())
                print()
            t = sel[['system_type', 'chi', 'area_ratio_nominal', 'path']].copy()
            t['existe'] = t['path'].map(lambda c: 'si' if os.path.isdir(str(c)) else 'NO')
            with pd.option_context('display.width', 250, 'display.max_colwidth', 140, 'display.max_rows', 500):
                print(t.sort_values(['system_type', 'chi', 'area_ratio_nominal']).to_string(index=False))
            print(f"\n{(t['existe'] == 'si').sum()} de {len(t)} carpetas existen en esta PC.")
            return
        if sel.empty:
            sys.exit("[!] Ninguna simulacion del indice cumple los filtros (probar con --listar).")
        carpetas += sel['path'].tolist()
    if not carpetas:
        sys.exit("[!] Pasar carpetas o --sistema/--chi/--area_ratio.")
    for c in carpetas:
        if not os.path.isdir(c):
            print(f"[!] no existe: {c}")
            continue
        analizar(c)


if __name__ == '__main__':
    main()
