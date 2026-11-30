"""OCR. Primary: Apple Vision via ocrmac. Fallback: rapidocr, only if that optional package is installed.
Missing OCR is a per-document skip, never a job failure."""
from __future__ import annotations

import io

from localrag.ingest.loaders import LoadSkip


def ocr_bytes(data: bytes) -> str:
    try:
        from ocrmac import ocrmac
        from PIL import Image
    except ImportError:
        return _rapidocr_fallback(data)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    results = ocrmac.OCR(image, recognition_level="accurate").recognize()
    return "\n".join(text for text, _conf, _box in results if text.strip())


def _rapidocr_fallback(data: bytes) -> str:
    try:
        import numpy as np
        from PIL import Image
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise LoadSkip("OCR not available (ocrmac missing; rapidocr not installed)") from exc
    image = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    result = RapidOCR()(image)
    texts = getattr(result, "txts", None) or []
    return "\n".join(t for t in texts if t and t.strip())
