import cv2
import numpy as np
from collections import deque
from enum import Enum
from scipy.signal import find_peaks
from ultralytics import YOLO


# ══════════════════════════════════════════════════════════════════════════════
#  Enums
# ══════════════════════════════════════════════════════════════════════════════

class ModoSesion(Enum):
    EXPOSICION = "exposicion"
    LECTURA    = "lectura"
    RECORRIDO  = "recorrido"


class ClaseObjeto(Enum):
    NINGUNO  = "ninguno"
    LIBRO    = "libro"
    CELULAR  = "celular"
    TABLET   = "tablet"
    OTRO     = "otro"


# ══════════════════════════════════════════════════════════════════════════════
#  Keypoints COCO-17 (YOLOv8-pose)
# ══════════════════════════════════════════════════════════════════════════════
KP_NOSE       = 0
KP_OJO_IZQ    = 1
KP_OJO_DER    = 2
KP_OREJA_IZQ  = 3
KP_OREJA_DER  = 4
KP_HOMBRO_IZQ = 5
KP_HOMBRO_DER = 6
KP_CODO_IZQ   = 7
KP_CODO_DER   = 8
KP_MUNECA_IZQ = 9
KP_MUNECA_DER = 10
KP_CADERA_IZQ = 11
KP_CADERA_DER = 12

CONF_KP    = 0.35   # confianza mínima para usar un keypoint
CONF_OBJ   = 0.30   # confianza mínima para objetos
ROI_FACTOR = 0.50   # fracción inferior del frame = zona escritorios

MAPA_COCO = {
    "book":       ClaseObjeto.LIBRO,
    "cell phone": ClaseObjeto.CELULAR,
    "laptop":     ClaseObjeto.TABLET,
    "remote":     ClaseObjeto.CELULAR,
    "notebook":   ClaseObjeto.LIBRO,
}

PESOS = {
    ModoSesion.EXPOSICION: {
        "orientacion": 0.35, "torso": 0.15, "munecas": 0.10,
        "objeto": 0.15, "ritmo": 0.15, "coherencia": 0.10,
    },
    ModoSesion.LECTURA: {
        "orientacion": 0.05, "torso": 0.10, "munecas": 0.20,
        "objeto": 0.40, "ritmo": 0.15, "coherencia": 0.10,
    },
    ModoSesion.RECORRIDO: {
        "orientacion": 0.00, "torso": 0.15, "munecas": 0.20,
        "objeto": 0.35, "ritmo": 0.20, "coherencia": 0.10,
    },
}

BUFFER_FRAMES  = 60    # ~20s a 3fps en CPU
SKIP_OBJ       = 3     # procesar objetos cada N frames (aliviar CPU)


# ══════════════════════════════════════════════════════════════════════════════
#  Procesador
# ══════════════════════════════════════════════════════════════════════════════

class ProcesadorAtencion:
    def __init__(self):
        print("[INFO] Cargando yolov8n-pose.pt ...")
        # Un solo modelo nano para pose + tracking
        self.modelo_pose = YOLO("yolov8n-pose.pt")

        # Modelo nano separado para objetos en ROI
        print("[INFO] Cargando yolov8n.pt para objetos ...")
        self.modelo_obj = YOLO("yolov8n.pt")

        # Calentar en CPU con imagen pequeña
        _dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.modelo_pose.predict(_dummy, verbose=False, imgsz=320)
        self.modelo_obj.predict(_dummy, verbose=False, imgsz=320)
        print("[OK] Modelos listos (CPU).")

        self.modo = ModoSesion.EXPOSICION

        # Buffers por track_id
        self._buf_y:  dict[int, deque] = {}
        self._buf_x:  dict[int, deque] = {}
        self._cache_obj: dict[int, tuple] = {}   # último objeto detectado
        self._posicion:  dict[int, tuple] = {}   # col, fila estimada

        self._frame_count = 0
        self._objetos_cache: list = []   # objetos del último análisis YOLO

    def set_modo(self, modo: ModoSesion):
        self.modo = modo

    # ── Preprocesado liviano ──────────────────────────────────────────────────
    @staticmethod
    def _clahe(frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return cv2.cvtColor(cv2.merge([c.apply(l), a, b]), cv2.COLOR_LAB2BGR)

    # ══════════════════════════════════════════════════════════════════════════
    #  Frame principal
    # ══════════════════════════════════════════════════════════════════════════

    def procesar_frame(self, frame: np.ndarray) -> dict:
        h, w = frame.shape[:2]
        self._frame_count += 1

        # CLAHE rápido para mejorar detección en aula
        frame_proc = self._clahe(frame)

        # ── 1. YOLO Pose + ByteTrack (cada frame) ────────────────────────────
        res_pose = self.modelo_pose.track(
            frame_proc,
            persist=True,
            verbose=False,
            device="cpu",
            imgsz=640,        # 640 es buen balance CPU/precisión
            conf=0.30,
            iou=0.45,
            tracker="bytetrack.yaml",
            classes=[0],      # solo personas
        )

        # ── 2. YOLO objetos — solo cada SKIP_OBJ frames ──────────────────────
        roi_y = int(h * ROI_FACTOR)
        if self._frame_count % SKIP_OBJ == 0:
            roi = frame_proc[roi_y:h, 0:w]
            res_obj = self.modelo_obj.predict(
                roi,
                verbose=False,
                device="cpu",
                imgsz=320,    # resolución reducida para objetos
                conf=CONF_OBJ,
            )
            self._objetos_cache = self._parsear_objetos(res_obj, roi_y)

        objetos = self._objetos_cache

        # ── 3. Construir datos por alumno ─────────────────────────────────────
        alumnos = []
        boxes  = res_pose[0].boxes
        keypts = res_pose[0].keypoints

        if boxes is not None and keypts is not None:
            ids = (boxes.id.int().cpu().tolist()
                   if boxes.id is not None
                   else list(range(len(boxes))))

            for idx, tid in enumerate(ids):
                x1, y1, x2, y2 = map(int, boxes.xyxy[idx].cpu().numpy())
                kp_xy   = keypts.xy[idx].cpu().numpy()    # (17, 2)
                kp_conf = keypts.conf[idx].cpu().numpy()  # (17,)

                self._actualizar_buffers(tid, kp_xy, kp_conf, w, h)
                self._actualizar_posicion(tid, x1, x2, y1, y2, w, h)

                s_ori   = self._score_orientacion(kp_xy, kp_conf)
                s_torso = self._score_torso(kp_xy, kp_conf)
                s_mun   = self._score_munecas(kp_xy, kp_conf, y1, y2, h)
                s_ritmo = self._score_ritmo(tid)
                obj, s_obj = self._score_objeto(objetos, x1, x2)
                s_coh   = 0.70  # se recalcula grupalmente

                alumnos.append({
                    "track_id":  tid,
                    "bbox":      (x1, y1, x2, y2),
                    "kp_xy":     kp_xy,
                    "kp_conf":   kp_conf,
                    "objeto":    obj,
                    "posicion":  self._posicion.get(tid, (0, 0)),
                    "scores": {
                        "orientacion": s_ori,
                        "torso":       s_torso,
                        "munecas":     s_mun,
                        "objeto":      s_obj,
                        "ritmo":       s_ritmo,
                        "coherencia":  s_coh,
                    },
                    "atencion": 0,
                })

        # ── 4. Coherencia grupal + índice final ───────────────────────────────
        s_coh = self._score_coherencia(alumnos)
        pesos = PESOS[self.modo]
        for a in alumnos:
            a["scores"]["coherencia"] = s_coh
            s = a["scores"]
            indice = sum(s[k] * pesos[k] for k in pesos)
            a["atencion"] = max(0, min(100, int(indice * 100)))

        return {
            "alumnos": alumnos,
            "objetos": objetos,
            "roi_y":   roi_y,
        }

    # ══════════════════════════════════════════════════════════════════════════
    #  Señales
    # ══════════════════════════════════════════════════════════════════════════

    def _score_orientacion(self, kp_xy, kp_conf) -> float:
        if self.modo == ModoSesion.RECORRIDO:
            return 0.5

        def ok(i): return kp_conf[i] >= CONF_KP

        # YAW — asimetría nariz↔orejas
        score_yaw = 0.70
        if ok(KP_NOSE):
            nose_x = kp_xy[KP_NOSE][0]
            if ok(KP_OREJA_IZQ) and ok(KP_OREJA_DER):
                d_izq = abs(nose_x - kp_xy[KP_OREJA_IZQ][0])
                d_der = abs(nose_x - kp_xy[KP_OREJA_DER][0])
                total = d_izq + d_der + 1e-6
                score_yaw = max(0.0, 1.0 - abs(d_izq - d_der) / total * 2.2)
            elif ok(KP_OREJA_IZQ) or ok(KP_OREJA_DER):
                score_yaw = 0.40  # solo una oreja visible → girado

        # PITCH — nariz relativa a hombros
        score_pitch = 0.70
        if ok(KP_NOSE) and ok(KP_HOMBRO_IZQ) and ok(KP_HOMBRO_DER):
            nose_y   = kp_xy[KP_NOSE][1]
            hombro_y = (kp_xy[KP_HOMBRO_IZQ][1] + kp_xy[KP_HOMBRO_DER][1]) / 2
            sep_h    = abs(kp_xy[KP_HOMBRO_IZQ][0] - kp_xy[KP_HOMBRO_DER][0]) + 1e-6
            ratio    = (hombro_y - nose_y) / sep_h  # > 0 = nariz arriba de hombros

            if self.modo == ModoSesion.LECTURA:
                score_pitch = 0.85 if ratio < 0.8 else 1.0
            else:
                score_pitch = max(0.0, 1.0 - abs(ratio - 1.5) / 1.5)

        return score_yaw * 0.55 + score_pitch * 0.45

    def _score_torso(self, kp_xy, kp_conf) -> float:
        def ok(i): return kp_conf[i] >= CONF_KP
        if not (ok(KP_HOMBRO_IZQ) and ok(KP_HOMBRO_DER)):
            return 0.65
        dy  = abs(kp_xy[KP_HOMBRO_IZQ][1] - kp_xy[KP_HOMBRO_DER][1])
        sep = abs(kp_xy[KP_HOMBRO_IZQ][0] - kp_xy[KP_HOMBRO_DER][0]) + 1e-6
        return max(0.0, 1.0 - (dy / sep) * 2.5)

    def _score_munecas(self, kp_xy, kp_conf, y1, y2, h) -> float:
        def ok(i): return kp_conf[i] >= CONF_KP
        munecas = []
        if ok(KP_MUNECA_IZQ): munecas.append(kp_xy[KP_MUNECA_IZQ])
        if ok(KP_MUNECA_DER): munecas.append(kp_xy[KP_MUNECA_DER])
        if not munecas:
            return 0.65

        ref_y = None
        if ok(KP_HOMBRO_IZQ) and ok(KP_HOMBRO_DER):
            ref_y = (kp_xy[KP_HOMBRO_IZQ][1] + kp_xy[KP_HOMBRO_DER][1]) / 2

        scores = []
        for m in munecas:
            my = m[1]
            if ref_y is not None:
                if my < ref_y * 0.95:   scores.append(0.15)   # levantada al rostro
                elif my < ref_y * 1.15: scores.append(0.60)   # nivel hombros
                else:                   scores.append(0.85)   # escritorio
            else:
                pos = (my - y1) / max(y2 - y1, 1)
                if pos < 0.35:   scores.append(0.20)
                elif pos < 0.65: scores.append(0.65)
                else:            scores.append(0.85)

        return float(np.mean(scores))

    def _score_ritmo(self, tid: int) -> float:
        arr_y = np.array(self._buf_y.get(tid, []))
        arr_x = np.array(self._buf_x.get(tid, []))

        if len(arr_y) < 10:
            return 0.70

        std_y  = float(np.std(arr_y))
        std_x  = float(np.std(arr_x))
        mean_y = float(np.mean(arr_y))

        if len(arr_y) >= 20:
            norm = (arr_y - arr_y.mean()) / (arr_y.std() + 1e-6)
            pu, _ = find_peaks( norm, height=0.35, distance=3)
            pd, _ = find_peaks(-norm, height=0.35, distance=3)
            freq  = min(len(pu), len(pd)) / len(arr_y)
            if 0.04 < freq < 0.22:
                return 0.92   # oscilación rítmica → copia apuntes

        if std_y < 0.012 and mean_y > 0.56: return 0.18  # cabeza baja quieta
        if std_x > 0.045:                   return 0.22  # movimiento lateral
        if std_y < 0.012:                   return 0.88  # estable al frente
        return max(0.30, 1.0 - std_y * 6.5)

    def _parsear_objetos(self, res, roi_y: int) -> list:
        objetos = []
        if not res or res[0].boxes is None:
            return objetos
        for box in res[0].boxes:
            nombre = self.modelo_obj.names[int(box.cls[0])]
            clase  = MAPA_COCO.get(nombre, ClaseObjeto.OTRO)
            conf   = float(box.conf[0])
            bx1, by1, bx2, by2 = map(int, box.xyxy[0])
            objetos.append({
                "clase":       clase,
                "nombre_coco": nombre,
                "bbox":        (bx1, by1 + roi_y, bx2, by2 + roi_y),
                "conf":        conf,
            })
        return objetos

    def _score_objeto(self, objetos, ax1, ax2) -> tuple:
        base = {
            ClaseObjeto.LIBRO:   0.92,
            ClaseObjeto.TABLET:  0.55,
            ClaseObjeto.OTRO:    0.62,
            ClaseObjeto.CELULAR: 0.08,
            ClaseObjeto.NINGUNO: 0.65,
        }
        centro = (ax1 + ax2) / 2
        margen = (ax2 - ax1) * 1.0
        mejor = None; mejor_dist = float("inf")
        for obj in objetos:
            cx = (obj["bbox"][0] + obj["bbox"][2]) / 2
            d  = abs(cx - centro)
            if d < mejor_dist and d < margen:
                mejor_dist = d; mejor = obj
        if mejor is None:
            return ClaseObjeto.NINGUNO, 0.65
        s = base[mejor["clase"]] * min(1.0, 0.6 + mejor["conf"] * 0.8)
        return mejor["clase"], s

    def _score_coherencia(self, alumnos) -> float:
        if len(alumnos) < 3:
            return 0.70
        n = sum(1 for a in alumnos if a["scores"]["orientacion"] < 0.42)
        r = n / len(alumnos)
        if r >= 0.65: return 0.88
        if r >= 0.45: return 0.68
        return 0.52

    def _actualizar_buffers(self, tid, kp_xy, kp_conf, w, h):
        for buf in (self._buf_y, self._buf_x):
            if tid not in buf:
                buf[tid] = deque(maxlen=BUFFER_FRAMES)
        if kp_conf[KP_NOSE] >= CONF_KP:
            self._buf_y[tid].append(kp_xy[KP_NOSE][1] / h)
            self._buf_x[tid].append(kp_xy[KP_NOSE][0] / w)

    def _actualizar_posicion(self, tid, x1, x2, y1, y2, w, h):
        cx   = (x1 + x2) / (2 * w)
        alto = max((y2 - y1) / h, 0.01)
        fila = max(1, int(0.3 / alto))
        self._posicion[tid] = (round(cx, 2), fila)