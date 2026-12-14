from __future__ import annotations

import argparse
from typing import Any

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image

from src.perception_optional.sam3_backend.backend import SAM3Backend


class PredictTextPayload(BaseModel):
    image_png_b64: str
    prompt: str
    score_threshold: float = 0.0
    max_detections: int = 20


class SegmentBoxesPayload(BaseModel):
    image_png_b64: str
    boxes: list[list[float]]


def create_app(backend: SAM3Backend) -> FastAPI:
    app = FastAPI(title="SVLR optional SAM3 worker")

    @app.post("/predict_text")
    def predict_text(payload: PredictTextPayload) -> dict[str, Any]:
        image = Image.open(backend._bytes_from_b64(payload.image_png_b64)).convert(
            "RGB"
        )
        backend.score_threshold = float(payload.score_threshold)
        backend.max_detections = int(payload.max_detections)
        result = backend._predict_local(image, payload.prompt)
        return {
            "masks_npy_b64": [backend._npy_to_b64(mask) for mask in result["masks"]],
            "boxes": result["boxes"].tolist(),
            "scores": result["scores"].tolist(),
            "labels": result["labels"],
        }

    @app.post("/segment_boxes")
    def segment_boxes(payload: SegmentBoxesPayload) -> dict[str, Any]:
        image = Image.open(backend._bytes_from_b64(payload.image_png_b64)).convert(
            "RGB"
        )
        masks = backend._segment_boxes_local(image, payload.boxes)
        return {"masks_npy_b64": [backend._npy_to_b64(mask) for mask in masks]}

    @app.get("/health")
    def health():
        return {"ok": True, "backend": "sam3"}

    return app


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the optional SAM3 worker for SVLR"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7868)
    parser.add_argument("--repo-path", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    backend = SAM3Backend(provider="local", repo_path=args.repo_path or None)
    app = create_app(backend)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
