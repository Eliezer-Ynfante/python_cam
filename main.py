import os, time
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
from procesador import (
    ProcesadorAtencion, ModoSesion, ClaseObjeto,
    KP_NOSE, KP_OJO_IZQ, KP_OJO_DER,
    KP_OREJA_IZQ, KP_OREJA_DER,
    KP_HOMBRO_IZQ, KP_HOMBRO_DER,
    KP_MUNECA_IZQ, KP_MUNECA_DER,
    KP_CADERA_IZQ, KP_CADERA_DER,
    CONF_KP, ROI_FACTOR,
)

# ── Paleta ────────────────────────────────────────────────────────────────────
def color_atencion(pct):
    if pct >= 70: return (0, 210, 100)
    if pct >= 50: return (0, 185, 255)
    return (30, 30, 230)

COLOR_OBJ = {
    ClaseObjeto.LIBRO:   (0, 210, 100),
    ClaseObjeto.TABLET:  (0, 185, 255),
    ClaseObjeto.CELULAR: (30, 30, 230),
    ClaseObjeto.OTRO:    (160, 160, 0),
    ClaseObjeto.NINGUNO: (110, 110, 110),
}
ICONO_OBJ = {
    ClaseObjeto.LIBRO:   "[libro]",
    ClaseObjeto.TABLET:  "[tablet]",
    ClaseObjeto.CELULAR: "[CEL!]",
    ClaseObjeto.OTRO:    "[obj]",
    ClaseObjeto.NINGUNO: "",
}
CICLO_MODOS = [ModoSesion.EXPOSICION, ModoSesion.LECTURA, ModoSesion.RECORRIDO]
NOMBRE_MODO = {
    ModoSesion.EXPOSICION: "EXPOSICION",
    ModoSesion.LECTURA:    "LECTURA / TRABAJO",
    ModoSesion.RECORRIDO:  "RECORRIDO DOCENTE",
}
COLOR_MODO = {
    ModoSesion.EXPOSICION: (0, 210, 100),
    ModoSesion.LECTURA:    (0, 185, 255),
    ModoSesion.RECORRIDO:  (180, 140, 0),
}

SKELETON = [
    (KP_NOSE, KP_OJO_IZQ), (KP_NOSE, KP_OJO_DER),
    (KP_OJO_IZQ, KP_OREJA_IZQ), (KP_OJO_DER, KP_OREJA_DER),
    (KP_HOMBRO_IZQ, KP_HOMBRO_DER),
    (KP_HOMBRO_IZQ, KP_MUNECA_IZQ),
    (KP_HOMBRO_DER, KP_MUNECA_DER),
    (KP_HOMBRO_IZQ, KP_CADERA_IZQ),
    (KP_HOMBRO_DER, KP_CADERA_DER),
]


def dibujar_pose(frame, kp_xy, kp_conf, color):
    for i, j in SKELETON:
        if kp_conf[i] >= CONF_KP and kp_conf[j] >= CONF_KP:
            cv2.line(frame,
                     tuple(kp_xy[i].astype(int)),
                     tuple(kp_xy[j].astype(int)),
                     color, 1)
    for i in [KP_NOSE, KP_HOMBRO_IZQ, KP_HOMBRO_DER,
               KP_MUNECA_IZQ, KP_MUNECA_DER]:
        if kp_conf[i] >= CONF_KP:
            pt = tuple(kp_xy[i].astype(int))
            cv2.circle(frame, pt, 4, color, -1)
            cv2.circle(frame, pt, 6, (255, 255, 255), 1)


def dibujar_alumno(frame, alumno):
    x1, y1, x2, y2 = alumno["bbox"]
    pct    = alumno["atencion"]
    objeto = alumno["objeto"]
    tid    = alumno["track_id"]
    _, fila = alumno["posicion"]
    color  = color_atencion(pct)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    dibujar_pose(frame, alumno["kp_xy"], alumno["kp_conf"], color)

    cv2.putText(frame, f"#{tid} {pct}%",
                (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(frame, f"F{fila}",
                (x2 + 3, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (150, 150, 150), 1)

    icono = ICONO_OBJ.get(objeto, "")
    if icono:
        cv2.putText(frame, icono,
                    (x1, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                    COLOR_OBJ.get(objeto, (180, 180, 0)), 2)

    # Barra de atención
    bw = x2 - x1
    cv2.rectangle(frame, (x1, y2 + 3), (x2, y2 + 9), (40, 40, 40), -1)
    cv2.rectangle(frame, (x1, y2 + 3),
                  (x1 + int(bw * pct / 100), y2 + 9), color, -1)

    # Scores laterales
    for i, (lbl, key) in enumerate([
        ("Ori", "orientacion"), ("Tor", "torso"),
        ("Mun", "munecas"),     ("Obj", "objeto"), ("Rit", "ritmo"),
    ]):
        val = alumno["scores"].get(key, 0)
        c = ((0, 200, 80) if val >= 0.65
             else (0, 175, 255) if val >= 0.45
             else (30, 30, 210))
        cv2.putText(frame, f"{lbl}:{val:.2f}",
                    (x2 + 4, y1 + 14 + i * 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, c, 1)


def dibujar_objetos(frame, objetos):
    for obj in objetos:
        bx1, by1, bx2, by2 = obj["bbox"]
        color = COLOR_OBJ.get(obj["clase"], (160, 160, 0))
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 1)
        cv2.putText(frame, f"{obj['nombre_coco']} {obj['conf']:.0%}",
                    (bx1, by1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)


def dibujar_dashboard(frame, datos, modo, fps):
    h, w = frame.shape[:2]
    alumnos = datos["alumnos"]
    objetos = datos["objetos"]
    roi_y   = datos["roi_y"]

    # Fondo superior
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)

    ig     = (sum(a["atencion"] for a in alumnos) // max(len(alumnos), 1)
              if alumnos else 0)
    n_cel  = sum(1 for a in alumnos if a["objeto"] == ClaseObjeto.CELULAR)
    n_lib  = sum(1 for a in alumnos if a["objeto"] == ClaseObjeto.LIBRO)

    cv2.putText(frame, "MONITOR DE ATENCION",
                (12, 24), cv2.FONT_HERSHEY_TRIPLEX, 0.60, (255, 255, 255), 1)
    cv2.putText(frame, f"CLASE: {ig}%",
                (12, 58), cv2.FONT_HERSHEY_DUPLEX, 0.88, color_atencion(ig), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

    cv2.putText(frame, f"Alumnos: {len(alumnos)}",    (w-185, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
    cv2.putText(frame, f"Con libro: {n_lib}",         (w-185, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 210, 100), 1)
    cv2.putText(frame, f"Celulares: {n_cel}",         (w-185, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                (30, 30, 230) if n_cel else (110, 110, 110), 1)
    cv2.putText(frame, f"Obj YOLO: {len(objetos)}",   (w-185, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 0), 1)

    # Línea ROI
    cv2.line(frame, (0, roi_y), (w, roi_y), (70, 70, 70), 1)
    cv2.putText(frame, "zona escritorios",
                (4, roi_y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.32, (90, 90, 90), 1)

    # Barra modo
    ov2 = frame.copy()
    cv2.rectangle(ov2, (0, h - 32), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(ov2, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, f"MODO: {NOMBRE_MODO[modo]}",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, COLOR_MODO[modo], 1)
    cv2.putText(frame, "[M] modo  [ESC] salir",
                (w - 208, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.36, (110, 110, 110), 1)

    if modo == ModoSesion.RECORRIDO:
        cv2.putText(frame, "METRICAS SUSPENDIDAS",
                    (int(w * 0.20), h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 185, 255), 2)


def iniciar_demo():
    cap = cv2.VideoCapture(0)
    for rw, rh in [(1280, 720), (960, 540), (640, 480)]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  rw)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, rh)
        if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == rw:
            break

    print(f"[Camara] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    proc     = ProcesadorAtencion()
    modo_idx = 0
    t_prev   = time.time()
    fps      = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        datos = proc.procesar_frame(frame)

        dibujar_objetos(frame, datos["objetos"])
        for a in datos["alumnos"]:
            dibujar_alumno(frame, a)

        t_now  = time.time()
        fps    = 0.85 * fps + 0.15 / max(t_now - t_prev, 1e-5)
        t_prev = t_now

        dibujar_dashboard(frame, datos, proc.modo, fps)
        cv2.imshow("Sistema : ) — Control de Aula", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == 27:
            break
        elif tecla in (ord('m'), ord('M')):
            modo_idx = (modo_idx + 1) % len(CICLO_MODOS)
            proc.set_modo(CICLO_MODOS[modo_idx])
            print(f"[Modo] → {NOMBRE_MODO[CICLO_MODOS[modo_idx]]}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    iniciar_demo()