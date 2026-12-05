from pathlib import Path
import cv2
import numpy as np
from utils import center_shape, mask_hsv

# extensoes aceitas para imagem e video
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def process_frame(
    frame: np.ndarray,
    lower_hsv: np.ndarray,
    upper_hsv: np.ndarray,
    min_area: int = 800,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Applies the color segmentation pipeline and returns (output, mask, object_count)."""
    # 1. suaviza a imagem para tirar ruido e converte para HSV
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # 2. mascara com a faixa de cor escolhida
    mask = mask_hsv(hsv, lower_hsv, upper_hsv)

    # 3. morfologia: abertura tira pontinhos soltos e fechamento tapa buracos
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. acha os contornos dos objetos na mascara
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = frame.copy()
    object_count = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        # ignora objetos muito pequenos
        if area > min_area:
            object_count += 1
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = center_shape(contour)
            # desenha a caixa, o centro e o texto com as infos
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(output, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(
                output,
                f"#{object_count} | Area: {int(area)} | Center: ({cx}, {cy})",
                (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

    # mostra o total de objetos no canto da imagem
    cv2.putText(
        output,
        f"Objects detected: {object_count}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )

    return output, mask, object_count


def main() -> None:
    # arquivo de entrada (pode ser imagem ou video)
    input_path = Path("dados/exemplo_2.jpg")  # Change to .mp4, .avi, etc. for video
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado em {input_path}")

    # faixa HSV da cor verde (mudar aqui para outra cor)
    lower_hsv = np.array([35, 80, 80], dtype=np.uint8)
    upper_hsv = np.array([85, 255, 255], dtype=np.uint8)
    min_area = 800

    ext = input_path.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        frame = cv2.imread(str(input_path))
        if frame is None:
            raise ValueError(f"Não foi possível ler a imagem: {input_path}")

        output, mask, _ = process_frame(frame, lower_hsv, upper_hsv, min_area=min_area)
        cv2.imshow("Original com Deteccao", output)
        cv2.imshow("Mascara HSV", mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    elif ext in VIDEO_EXTENSIONS:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Não foi possível abrir o vídeo: {input_path}")

        try:
            while True:
                # le um frame por vez ate o video acabar
                ret, frame = cap.read()
                if not ret:
                    break

                output, mask, _ = process_frame(frame, lower_hsv, upper_hsv, min_area=min_area)
                cv2.imshow("Original com Deteccao", output)
                cv2.imshow("Mascara HSV", mask)

                # aperta q ou ESC para sair
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    else:
        raise ValueError(f"Formato não suportado: {ext}")


if __name__ == "__main__":
      main()
