from pathlib import Path

import cv2


def image_write(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"이미지 저장 실패: {path}")
    encoded.tofile(str(path))
