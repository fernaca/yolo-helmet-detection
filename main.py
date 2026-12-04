from collections import deque
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Modelo a usar: cambiá esta línea para comparar
#   "best Fernando.pt" -> clases: head, helmet
#   "best_250.pt"      -> clases: helmet, no-helmet, no-vest, person, vest
MODEL_PATH = "best_250.pt"

CAMERA_INDEX = 0

# Confianza mínima general (por defecto YOLO usa 0.25, que da muchos falsos positivos)
CONF_GENERAL = 0.50
# Al casco le pedimos más confianza, porque es donde aparecen los falsos "helmet"
CONF_HELMET = 0.65

# Estabilidad: el casco se confirma solo si aparece en al menos
# HELMET_MIN_FRAMES de los últimos HELMET_WINDOW frames
HELMET_WINDOW = 10
HELMET_MIN_FRAMES = 7

# Nombres de clase según cada modelo (se comparan en minúsculas)
HELMET_CLASSES = {"helmet"}
NO_HELMET_CLASSES = {"head", "no-helmet"}
PERSON_CLASSES = {"person"} | HELMET_CLASSES | NO_HELMET_CLASSES

# Zona peligrosa (x, y de la esquina superior izquierda, ancho, alto)
danger_zone = {
    'x': 0,
    'y': 0,
    'width': 300,
    'height': 250
}

# Titileo de la alarma
blink_interval = 0.5  # Segundos entre cambios

# Grabación de la salida (tecla 'r' para empezar/parar)
RECORDINGS_DIR = Path(__file__).parent / "grabaciones"


def is_person_in_danger_zone(box, danger_zone) -> bool:
    """
    Verifica si el centro de una caja delimitadora está dentro de la zona peligrosa
    """
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return (danger_zone['x'] <= center_x <= danger_zone['x'] + danger_zone['width'] and
            danger_zone['y'] <= center_y <= danger_zone['y'] + danger_zone['height'])


def min_conf_for(class_name: str) -> float:
    """Devuelve la confianza mínima exigida para una clase"""
    return CONF_HELMET if class_name in HELMET_CLASSES else CONF_GENERAL


def load_model(path: str) -> YOLO:
    """Carga el modelo YOLO, cortando con un mensaje claro si falla"""
    model_file = Path(__file__).parent / path
    if not model_file.exists():
        sys.exit(f"ERROR: no se encontró el modelo '{model_file}'")
    try:
        return YOLO(str(model_file))
    except Exception as e:
        sys.exit(f"ERROR: no se pudo cargar el modelo '{model_file}': {e}")


def draw_danger_zone(frame, in_danger: bool, show_red: bool) -> None:
    """Dibuja la zona peligrosa: roja titilante si hay persona, amarilla si no"""
    p1 = (danger_zone['x'], danger_zone['y'])
    p2 = (danger_zone['x'] + danger_zone['width'], danger_zone['y'] + danger_zone['height'])
    text_pos = (danger_zone['x'] + 10, danger_zone['y'] + 30)

    overlay = frame.copy()
    if in_danger and show_red:
        cv2.rectangle(overlay, p1, p2, (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        cv2.rectangle(frame, p1, p2, (0, 0, 255), 4)
        cv2.putText(frame, "PELIGRO!", text_pos,
                    cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 3)
    else:
        cv2.rectangle(overlay, p1, p2, (0, 255, 255), -1)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        cv2.rectangle(frame, p1, p2, (0, 255, 255), 2)
        cv2.putText(frame, "Zona Peligrosa", text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)


def draw_helmet_status(frame, person_seen: bool, helmet_confirmed: bool) -> None:
    """Muestra abajo a la izquierda el estado del casco ya estabilizado"""
    if not person_seen:
        text, color = "Sin persona", (200, 200, 200)
    elif helmet_confirmed:
        text, color = "CON CASCO", (0, 200, 0)
    else:
        text, color = "SIN CASCO", (0, 0, 255)

    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 45), (260, h), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, h - 12), cv2.FONT_HERSHEY_DUPLEX, 1, color, 2)


def start_recording(frame, fps: float):
    """Abre un archivo .mp4 nuevo para grabar; devuelve (writer, ruta) o (None, None)"""
    try:
        RECORDINGS_DIR.mkdir(exist_ok=True)
    except OSError as e:
        print(f"ERROR: no se pudo crear la carpeta de grabaciones: {e}")
        return None, None

    path = RECORDINGS_DIR / f"salida_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    h, w = frame.shape[:2]
    # Se graba a los FPS reales del loop para que el video no quede acelerado
    fps = max(1.0, min(fps, 30.0))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        print(f"ERROR: no se pudo crear el video '{path}'")
        return None, None

    print(f"Grabando en {path} a {fps:.1f} FPS...")
    return writer, path


def convert_for_web(path: Path) -> None:
    """
    Convierte el video a H.264 con ffmpeg. El 'mp4v' de OpenCV no se
    reproduce en navegadores (ni en GitHub); el H.264 sí.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("Aviso: no se encontró ffmpeg; queda solo el .mp4 original.")
        return

    out = path.with_name(path.stem + "_web.mp4")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(path),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28",
           "-movflags", "+faststart", str(out)]
    try:
        subprocess.run(cmd, check=True)
        print(f"Video para web: {out}")
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"ERROR al convertir con ffmpeg: {e}")


def main() -> None:
    model = load_model(MODEL_PATH)
    print(f"Modelo: {MODEL_PATH} | clases: {model.names}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit(f"ERROR: no se pudo abrir la cámara {CAMERA_INDEX}")

    helmet_history = deque(maxlen=HELMET_WINDOW)
    last_blink_time = time.time()
    show_red = True

    writer, record_path = None, None
    fps_estimate = 10.0          # Promedio móvil de los FPS reales del loop
    last_frame_time = time.time()

    print("Teclas: 'r' = grabar/parar, 'q' = salir")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No se pudo leer un frame de la cámara, saliendo.")
                break

            # Espejar la imagen horizontalmente
            frame = cv2.flip(frame, 1)

            # Detección (conf baja acá; el filtro fino por clase se hace abajo)
            result = model(frame, conf=CONF_GENERAL, verbose=False)[0]

            # Filtrar cajas por clase y confianza
            keep = []
            person_in_danger = False
            person_seen = False
            helmet_seen = False

            for i, box in enumerate(result.boxes):
                class_name = model.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                if conf < min_conf_for(class_name):
                    continue
                keep.append(i)

                if class_name in HELMET_CLASSES:
                    helmet_seen = True
                if class_name in PERSON_CLASSES:
                    person_seen = True
                    xyxy = box.xyxy[0].cpu().numpy()
                    if is_person_in_danger_zone(xyxy, danger_zone):
                        person_in_danger = True

            # Estabilizar el casco entre frames para evitar parpadeos
            helmet_history.append(helmet_seen)
            helmet_confirmed = sum(helmet_history) >= HELMET_MIN_FRAMES

            # Dibujar solo las cajas que pasaron el filtro
            annotated_frame = result[keep].plot()

            # Controlar el titileo
            current_time = time.time()
            if current_time - last_blink_time >= blink_interval:
                show_red = not show_red
                last_blink_time = current_time

            draw_danger_zone(annotated_frame, person_in_danger, show_red)
            draw_helmet_status(annotated_frame, person_seen, helmet_confirmed)

            # Medir FPS reales (promedio móvil para suavizar)
            now = time.time()
            dt = now - last_frame_time
            last_frame_time = now
            if dt > 0:
                fps_estimate = 0.9 * fps_estimate + 0.1 * (1.0 / dt)

            # Grabar el frame ANTES de dibujar el indicador REC, así no sale en el video
            if writer is not None:
                writer.write(annotated_frame)
                cv2.circle(annotated_frame, (annotated_frame.shape[1] - 25, 25), 10, (0, 0, 255), -1)
                cv2.putText(annotated_frame, "REC", (annotated_frame.shape[1] - 85, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Deteccion de cascos", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                if writer is None:
                    writer, record_path = start_recording(annotated_frame, fps_estimate)
                else:
                    writer.release()
                    writer = None
                    print(f"Grabación guardada: {record_path}")
                    convert_for_web(record_path)
    except KeyboardInterrupt:
        print("Interrumpido por el usuario.")
    finally:
        # Si se sale grabando, cerrar y convertir igual el video
        if writer is not None:
            writer.release()
            print(f"Grabación guardada: {record_path}")
            convert_for_web(record_path)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
