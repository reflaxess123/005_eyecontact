import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

class EyeMaskGenerator:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Индексы точек для глаз
        self.LEFT_EYE = [33, 133, 160, 159, 158, 157, 173, 246]
        self.RIGHT_EYE = [362, 263, 387, 386, 385, 384, 398, 466]

    def get_eye_mask(self, frame):
        """Создать маску с белыми кругами на месте глаз"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        h, w = frame.shape[:2]
        # Черный фон
        mask = np.zeros((h, w, 3), dtype=np.uint8)

        if not results.multi_face_landmarks:
            return mask

        landmarks = results.multi_face_landmarks[0].landmark

        # Получаем координаты левого глаза
        left_eye_points = []
        for idx in self.LEFT_EYE:
            landmark = landmarks[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            left_eye_points.append([x, y])
        left_eye_points = np.array(left_eye_points, dtype=np.int32)

        # Получаем координаты правого глаза
        right_eye_points = []
        for idx in self.RIGHT_EYE:
            landmark = landmarks[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            right_eye_points.append([x, y])
        right_eye_points = np.array(right_eye_points, dtype=np.int32)

        # Рисуем белые эллипсы
        # Левый глаз
        left_x, left_y, left_w, left_h = cv2.boundingRect(left_eye_points)
        left_center = (left_x + left_w // 2, left_y + left_h // 2)
        left_axes = (left_w // 2 + 5, left_h // 2 + 5)  # +5 для небольшого запаса
        cv2.ellipse(mask, left_center, left_axes, 0, 0, 360, (255, 255, 255), -1)

        # Правый глаз
        right_x, right_y, right_w, right_h = cv2.boundingRect(right_eye_points)
        right_center = (right_x + right_w // 2, right_y + right_h // 2)
        right_axes = (right_w // 2 + 5, right_h // 2 + 5)
        cv2.ellipse(mask, right_center, right_axes, 0, 0, 360, (255, 255, 255), -1)

        return mask

    def process_video(self, input_path, output_path):
        """Обработать видео и создать маску"""
        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            print(f"Ошибка: не могу открыть {input_path}")
            return False

        # Параметры видео
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"\n[{input_path.name}]")
        print(f"  Размер: {width}x{height} @ {fps}fps")
        print(f"  Кадров: {total_frames}")

        # Writer для маски
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Создаем маску
            mask_frame = self.get_eye_mask(frame)
            out.write(mask_frame)

            frame_count += 1
            if frame_count % 30 == 0:
                progress = 100 * frame_count / total_frames
                print(f"  Прогресс: {frame_count}/{total_frames} ({progress:.1f}%)")

        cap.release()
        out.release()

        print(f"  [OK] Готово! Маска сохранена: {output_path}")
        return True


def main():
    input_dir = Path("in")
    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)

    # Поддерживаемые форматы
    video_extensions = [".mp4", ".mov", ".MP4", ".MOV"]

    # Находим все видео
    video_files = []
    for ext in video_extensions:
        video_files.extend(input_dir.glob(f"*{ext}"))

    if not video_files:
        print("Ошибка: не найдено видео в папке in/")
        print(f"Поддерживаемые форматы: {', '.join(video_extensions)}")
        return

    print(f"Найдено видео: {len(video_files)}")
    print("=" * 60)

    generator = EyeMaskGenerator()

    for video_file in video_files:
        # Выходной файл с суффиксом _mask
        output_name = video_file.stem + "_mask.mp4"
        output_path = output_dir / output_name

        generator.process_video(video_file, output_path)

    print("\n" + "=" * 60)
    print(f"Все готово! Обработано видео: {len(video_files)}")
    print(f"Результаты в папке: {output_dir}")


if __name__ == "__main__":
    main()
