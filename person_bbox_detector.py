from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    YOLO = None
    _YOLO_IMPORT_ERROR = exc
else:
    _YOLO_IMPORT_ERROR = None


Box = Tuple[int, int, int, int]


@dataclass(frozen=True)
class PersonBox:
    xyxy: Box
    confidence: float


@dataclass(frozen=True)
class PersonBBoxConfig:
    model_path: str = "yolov8n.pt"
    conf: float = 0.35
    imgsz: int = 640
    device: str = "auto"


class PersonBBoxDetector:
    """Detect person boxes with YOLO and draw them on BGR frames."""

    def __init__(self, config: PersonBBoxConfig = None) -> None:
        self.config = config or PersonBBoxConfig()
        self._validate_config()

        if YOLO is None:
            raise ImportError(
                "ultralytics is required. Install it with: "
                "python -m pip install ultralytics"
            ) from _YOLO_IMPORT_ERROR

        self.device = self._select_device(self.config.device)
        self._model = YOLO(self.config.model_path)

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a copy of frame_bgr with YOLO person boxes drawn."""
        self._validate_frame(frame_bgr)
        output = frame_bgr.copy()

        for box in self.detect(frame_bgr):
            self._draw_box(output, box)

        return output

    def detect(self, frame_bgr: np.ndarray) -> List[PersonBox]:
        """Return person boxes detected from a raw BGR frame."""
        self._validate_frame(frame_bgr)

        results = self._model.predict(
            frame_bgr,
            classes=[0],
            conf=self.config.conf,
            imgsz=self.config.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        image_height, image_width = frame_bgr.shape[:2]
        xyxy_list = self._to_numpy(boxes.xyxy)
        conf_list = self._to_numpy(boxes.conf)

        people: List[PersonBox] = []
        for xyxy, confidence in zip(xyxy_list, conf_list):
            clipped = self._clip_box(xyxy, image_width, image_height)
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            people.append(PersonBox(clipped, float(confidence)))

        return people

    def _validate_config(self) -> None:
        if self.config.conf < 0.0 or self.config.conf > 1.0:
            raise ValueError("conf must be between 0.0 and 1.0")
        if self.config.imgsz <= 0:
            raise ValueError("imgsz must be greater than 0")
        if not self.config.device:
            raise ValueError("device must not be empty")

    @staticmethod
    def _validate_frame(frame_bgr: np.ndarray) -> None:
        if frame_bgr is None:
            raise ValueError("frame_bgr must not be None")
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr must be a numpy.ndarray")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must be a BGR image with shape HxWx3")

    @staticmethod
    def _select_device(device: str) -> str:
        if device != "auto":
            return device

        try:
            import torch
        except ImportError:
            return "cpu"

        return "0" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _clip_box(xyxy: np.ndarray, image_width: int, image_height: int) -> Box:
        x1, y1, x2, y2 = xyxy[:4]
        return (
            max(0, min(image_width, int(round(float(x1))))),
            max(0, min(image_height, int(round(float(y1))))),
            max(0, min(image_width, int(round(float(x2))))),
            max(0, min(image_height, int(round(float(y2))))),
        )

    @staticmethod
    def _draw_box(frame_bgr: np.ndarray, person: PersonBox) -> None:
        x1, y1, x2, y2 = person.xyxy
        color = (0, 255, 0)

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

        label = "person {:.2f}".format(person.confidence)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )

        label_y = max(y1, text_height + baseline + 6)
        cv2.rectangle(
            frame_bgr,
            (x1, label_y - text_height - baseline - 6),
            (x1 + text_width + 8, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            frame_bgr,
            label,
            (x1 + 4, label_y - 4),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _to_numpy(value: object) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            return value.numpy()
        return np.asarray(value)
