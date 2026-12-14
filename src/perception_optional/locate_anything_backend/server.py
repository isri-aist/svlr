from __future__ import annotations

import argparse
from typing import Any

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image

from src.perception_optional.locate_anything_backend.backend import (
    LocateAnythingBackend,
)


class GroundReferencesPayload(BaseModel):
    image_png_b64: str
    references: list[str]
    candidate_objects: list[str] = []
    mask_backend: str | None = None
    max_boxes_per_reference: int | None = None


def create_app(backend: LocateAnythingBackend) -> FastAPI:
    app = FastAPI(title="SVLR optional LocateAnything worker")

    @app.post("/ground_references")
    def ground_references(payload: GroundReferencesPayload) -> dict[str, Any]:
        image = Image.open(backend._bytes_from_b64(payload.image_png_b64)).convert(
            "RGB"
        )
        old_mask_backend = backend.mask_backend
        old_max_boxes = backend.max_boxes_per_reference
        try:
            if payload.mask_backend:
                backend.mask_backend = (
                    str(payload.mask_backend).strip().lower().replace("-", "_")
                )
            if payload.max_boxes_per_reference is not None:
                backend.max_boxes_per_reference = max(
                    1, int(payload.max_boxes_per_reference)
                )
            result = backend._predict_local(
                image,
                [str(ref) for ref in payload.references],
                [str(item) for item in payload.candidate_objects],
            )
        finally:
            backend.mask_backend = old_mask_backend
            backend.max_boxes_per_reference = old_max_boxes

        detections = []
        for detection in result.get("detections", []):
            item = {key: value for key, value in detection.items() if key != "mask"}
            mask = detection.get("mask")
            if mask is not None:
                item["mask_npy_b64"] = backend._npy_to_b64(mask)
            detections.append(item)
        return {
            "detections": detections,
            "raw_response": result.get("raw_response", ""),
        }

    @app.get("/health")
    def health():
        return {"ok": True, "backend": "locate-anything"}

    return app


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the optional LocateAnything worker for SVLR"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7869)
    parser.add_argument("--model", default="nvidia/LocateAnything-3B")
    parser.add_argument(
        "--generation-mode", default="hybrid", choices=["fast", "slow", "hybrid"]
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--mask-backend", default="sam2", choices=["none", "sam2", "sam3"]
    )
    parser.add_argument("--sam2-repo-path", default="")
    parser.add_argument("--sam2-checkpoint", default="")
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--sam3-provider", default="http", choices=["http", "local"])
    parser.add_argument("--sam3-server-url", default="http://127.0.0.1:7868")
    parser.add_argument("--sam3-repo-path", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    backend = LocateAnythingBackend(
        provider="local",
        model=args.model,
        generation_mode=args.generation_mode,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        mask_backend=args.mask_backend,
        sam2_repo_path=args.sam2_repo_path or None,
        sam2_checkpoint=args.sam2_checkpoint or None,
        sam2_config=args.sam2_config,
        sam3_provider=args.sam3_provider,
        sam3_server_url=args.sam3_server_url,
        sam3_repo_path=args.sam3_repo_path or None,
    )
    app = create_app(backend)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
