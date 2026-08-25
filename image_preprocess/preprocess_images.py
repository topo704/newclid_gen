import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
import segmentation_models_pytorch as smp
from optimum.onnxruntime import ORTModelForVision2Seq
from PIL import Image
from transformers import AutoTokenizer, TrOCRProcessor, VisionEncoderDecoderModel
from ultralytics import YOLO

from annotator import (
    YOLO_CONFIDENCE_THRESHOLD,
    build_annotation_for_image,
    build_symbol_map,
    update_text_content_with_ocr,
    generate_annotation,
)


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
PIX2TEXT_DEFAULT_MODEL = "breezedeus/pix2text-mfr"
TEXO_DEFAULT_MODEL = "alephpi/FormulaNet"


class Pix2TextOCRBackend:
    def __init__(self, model_name):
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = ORTModelForVision2Seq.from_pretrained(model_name, use_cache=False)

    def recognize(self, image_path_or_pil, bboxes):
        if isinstance(image_path_or_pil, str):
            image = Image.open(image_path_or_pil).convert("RGB")
        else:
            image = image_path_or_pil.convert("RGB")

        gray_image = image.convert("L")
        binary_image = gray_image.point(lambda x: 0 if x < 128 else 255, "1")
        processed_image = binary_image.convert("RGB")

        crops = []
        for bbox in bboxes:
            x_center, y_center, width, height = bbox
            x_min, y_min = x_center - width / 2, y_center - height / 2
            x_max, y_max = x_center + width / 2, y_center + height / 2
            crops.append(processed_image.crop((x_min, y_min, x_max, y_max)))

        if not crops:
            return []

        pixel_values = self.processor(images=crops, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values)
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)


class TexoOCRBackend:
    def __init__(self, model_name_or_path, texo_repo_root):
        texo_src_path = texo_repo_root / "src"
        if str(texo_src_path) not in sys.path:
            sys.path.append(str(texo_src_path))

        # Register Texo custom encoder config/model so HF can load my_hgnetv2.
        import texo.utils.config  # noqa: F401
        from texo.data.processor import EvalMERImageProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name_or_path).to(self.device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.image_processor = EvalMERImageProcessor(image_size={"height": 384, "width": 384})

    def recognize(self, image_path_or_pil, bboxes):
        if isinstance(image_path_or_pil, str):
            image = Image.open(image_path_or_pil).convert("RGB")
        else:
            image = image_path_or_pil.convert("RGB")

        crops = []
        width, height = image.size
        for bbox in bboxes:
            x_center, y_center, box_width, box_height = bbox
            x_min = max(0, int(round(x_center - box_width / 2)))
            y_min = max(0, int(round(y_center - box_height / 2)))
            x_max = min(width, int(round(x_center + box_width / 2)))
            y_max = min(height, int(round(y_center + box_height / 2)))
            if x_max <= x_min or y_max <= y_min:
                continue
            crops.append(image.crop((x_min, y_min, x_max, y_max)))

        if not crops:
            return []

        tensors = [self.image_processor(crop) for crop in crops]
        pixel_values = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(pixel_values)
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)


def resolve_image_paths(input_path, limit=None):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {input_path}")
        return [input_path]

    image_paths = sorted(
        [path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS],
        key=lambda path: path.name,
    )
    if limit is not None:
        image_paths = image_paths[:limit]
    return image_paths


def load_models(yolo_model_path, unet_model_path, ocr_backend_name, ocr_model_name, texo_repo_root):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    yolo_model = YOLO(str(yolo_model_path))

    unet_model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    checkpoint = torch.load(str(unet_model_path), map_location=device)
    unet_model.load_state_dict(checkpoint)
    unet_model = unet_model.to(device)

    if ocr_backend_name == "pix2text":
        backend = Pix2TextOCRBackend(ocr_model_name or PIX2TEXT_DEFAULT_MODEL)
    elif ocr_backend_name == "texo":
        backend = TexoOCRBackend(ocr_model_name or TEXO_DEFAULT_MODEL, texo_repo_root=texo_repo_root)
    else:
        raise ValueError(f"Unsupported OCR backend: {ocr_backend_name}")

    return yolo_model, unet_model, backend


def get_added_point_ids(annotation):
    symbol_maps = build_symbol_map(annotation)
    labeled_point_ids = set(symbol_maps.get("point", {}).keys())
    return [point_id for point_id in annotation["points"] if point_id not in labeled_point_ids]


def draw_added_points_on_original(image_path, annotation, output_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    for point_id in get_added_point_ids(annotation):
        x, y = annotation["points"][point_id]
        label = annotation["point_id_to_identifier"][point_id]
        center = (int(round(x)), int(round(y)))
        cv2.circle(image, center, 6, (0, 0, 255), thickness=-1)
        cv2.putText(image, label, (center[0] + 8, center[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)

    cv2.imwrite(str(output_path), image)


def draw_detected_geometry(annotation, output_path):
    height = annotation["height"]
    width = annotation["width"]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for _, (p1_coords, p2_coords) in annotation["lines"].items():
        p1 = tuple(int(round(value)) for value in p1_coords)
        p2 = tuple(int(round(value)) for value in p2_coords)
        cv2.line(canvas, p1, p2, (255, 0, 0), thickness=2, lineType=cv2.LINE_AA)

    for _, (cx, cy, radius, _) in annotation["circles"].items():
        center = (int(round(cx)), int(round(cy)))
        cv2.circle(canvas, center, int(round(radius)), (0, 180, 0), thickness=2, lineType=cv2.LINE_AA)

    for point_id, (x, y) in annotation["points"].items():
        label = annotation["point_id_to_identifier"][point_id]
        center = (int(round(x)), int(round(y)))
        cv2.circle(canvas, center, 5, (0, 0, 255), thickness=-1)
        cv2.putText(canvas, label, (center[0] + 8, center[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)

    cv2.imwrite(str(output_path), canvas)


def save_result_json(annotation, output_path):
    payload = {
        "point_positions": annotation["point_positions"],
        "line_instances": list(dict.fromkeys(annotation["line_instances"])),
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def dump_intermediate_outputs(image_path, image_result_dir, class_to_index, yolo_model, ocr_backend):
    intermediate_dir = image_result_dir / "intermediate"
    text_crops_dir = intermediate_dir / "text_crops"
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    text_crops_dir.mkdir(parents=True, exist_ok=True)

    for path in intermediate_dir.glob("*.json"):
        path.unlink()
    for path in intermediate_dir.glob("*.png"):
        path.unlink()
    for path in text_crops_dir.glob("*"):
        path.unlink()

    class_names = list(class_to_index.keys())
    image_bgr = cv2.imread(str(image_path))
    overlay = image_bgr.copy()

    yolo_results = yolo_model.predict(source=str(image_path), conf=YOLO_CONFIDENCE_THRESHOLD, verbose=False)
    raw_detections = []

    if yolo_results and yolo_results[0].boxes is not None:
        boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
        classes = yolo_results[0].boxes.cls.cpu().numpy().astype(int)
        confidences = yolo_results[0].boxes.conf.cpu().numpy()
        for det_id, (box, cls_id, conf) in enumerate(zip(boxes, classes, confidences)):
            x1, y1, x2, y2 = [float(value) for value in box]
            class_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
            raw_detections.append(
                {
                    "det_id": det_id,
                    "class_id": int(cls_id),
                    "class_name": class_name,
                    "confidence": float(conf),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_xywh_center": [float((x1 + x2) / 2), float((y1 + y2) / 2), float(x2 - x1), float(y2 - y1)],
                }
            )

            color = (0, 255, 0) if class_name.startswith("text") else (255, 0, 0)
            cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{class_name}:{conf:.2f}"
            cv2.putText(overlay, label, (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    with open(intermediate_dir / "yolo_detections.json", "w", encoding="utf-8") as file:
        json.dump(raw_detections, file, indent=2, ensure_ascii=False)
    cv2.imwrite(str(intermediate_dir / "yolo_detections_overlay.png"), overlay)

    annotation_for_ocr = generate_annotation(yolo_model, str(image_path), class_to_index)
    annotation_for_ocr = update_text_content_with_ocr(annotation_for_ocr, str(image_path), ocr_backend=ocr_backend)
    text_symbols = []

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    for symbol_id, symbol_info in annotation_for_ocr.get("symbols", {}).items():
        symbol_type = symbol_info.get("type", "")
        if "text" not in symbol_type:
            continue

        cx, cy, box_width, box_height = symbol_info["bbox"]
        x_min = max(0, int(round(cx - box_width / 2)))
        y_min = max(0, int(round(cy - box_height / 2)))
        x_max = min(width, int(round(cx + box_width / 2)))
        y_max = min(height, int(round(cy + box_height / 2)))
        if x_max <= x_min or y_max <= y_min:
            continue

        crop = image.crop((x_min, y_min, x_max, y_max))
        crop_name = f"{symbol_id}_{symbol_type}.png".replace("/", "_")
        crop.save(text_crops_dir / crop_name)

        text_symbols.append(
            {
                "symbol_id": symbol_id,
                "symbol_type": symbol_type,
                "bbox_xywh_center": symbol_info["bbox"],
                "crop_file": crop_name,
                "ocr_raw": symbol_info.get("content"),
                "ocr_fixed": symbol_info.get("fixed_content"),
            }
        )

    with open(intermediate_dir / "ocr_text_symbols.json", "w", encoding="utf-8") as file:
        json.dump(text_symbols, file, indent=2, ensure_ascii=False)


def process_image(
    image_path,
    result_root,
    class_to_index,
    yolo_model,
    unet_model,
    ocr_backend,
    recover_missing_text_points=True,
    save_intermediate=False,
):
    annotation = build_annotation_for_image(
        image_path=str(image_path),
        class_to_index=class_to_index,
        yolo_model=yolo_model,
        unet_model=unet_model,
        ocr_backend=ocr_backend,
        output_path=None,
        recover_missing_text_points=recover_missing_text_points,
    )

    image_result_dir = result_root / image_path.stem
    image_result_dir.mkdir(parents=True, exist_ok=True)

    save_result_json(annotation, image_result_dir / "result.json")
    draw_added_points_on_original(image_path=image_path, annotation=annotation, output_path=image_result_dir / "original_with_added_points.png")
    draw_detected_geometry(annotation=annotation, output_path=image_result_dir / "detected_geometry.png")

    if save_intermediate:
        dump_intermediate_outputs(
            image_path=image_path,
            image_result_dir=image_result_dir,
            class_to_index=class_to_index,
            yolo_model=yolo_model,
            ocr_backend=ocr_backend,
        )


def main():
    base_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="Preprocess geometric images with AutoGPS models.")
    parser.add_argument("--input", required=True, help="Path to a single image or a directory of images.")
    parser.add_argument("--result-dir", default=str(base_dir / "result"), help="Directory used to store per-image result folders.")
    parser.add_argument(
        "--class-index-file",
        default=str(base_dir / "config" / "yolo_class_to_index.yaml"),
        help="Path to YOLO class mapping file.",
    )
    parser.add_argument(
        "--yolo-model-path",
        default=str(base_dir / "models" / "best-yolo11n-seg.pt"),
        help="Path to YOLO model weights.",
    )
    parser.add_argument(
        "--unet-model-path",
        default=str(base_dir / "models" / "best-unet.pth"),
        help="Path to U-Net model weights.",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=["texo", "pix2text"],
        default="texo",
        help="OCR backend selection.",
    )
    parser.add_argument(
        "--ocr-model-name",
        default=None,
        help="Model name/path for selected OCR backend. Defaults to alephpi/FormulaNet for texo and breezedeus/pix2text-mfr for pix2text.",
    )
    parser.add_argument(
        "--texo-repo-root",
        default=str(base_dir / "OCR" / "Texo"),
        help="Texo repository root path, used when --ocr-backend texo.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional limit when the input is a directory.")
    parser.add_argument(
        "--recover-missing-text-points",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recover missing points by inferring a point location from unmatched text-point boxes.",
    )
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Save intermediate outputs (YOLO detections, text crops, OCR outputs) under result/<image>/intermediate.",
    )
    args = parser.parse_args()

    result_root = Path(args.result_dir)
    result_root.mkdir(parents=True, exist_ok=True)

    with open(args.class_index_file, "r", encoding="utf-8") as file:
        class_to_index = yaml.safe_load(file)

    image_paths = resolve_image_paths(args.input, limit=args.limit)
    if not image_paths:
        raise ValueError(f"No supported images found in: {args.input}")

    yolo_model, unet_model, ocr_backend = load_models(
        yolo_model_path=args.yolo_model_path,
        unet_model_path=args.unet_model_path,
        ocr_backend_name=args.ocr_backend,
        ocr_model_name=args.ocr_model_name,
        texo_repo_root=Path(args.texo_repo_root),
    )

    failures = []
    for image_path in image_paths:
        print(f"Processing {image_path.name} ...")
        try:
            process_image(
                image_path=image_path,
                result_root=result_root,
                class_to_index=class_to_index,
                yolo_model=yolo_model,
                unet_model=unet_model,
                ocr_backend=ocr_backend,
                recover_missing_text_points=args.recover_missing_text_points,
                save_intermediate=args.save_intermediate,
            )
        except Exception as exc:
            failures.append((image_path.name, str(exc)))
            print(f"Failed to process {image_path.name}: {exc}")

    print(f"Finished. Results saved to: {result_root}")
    if failures:
        print("Failures:")
        for image_name, error_message in failures:
            print(f"  {image_name}: {error_message}")


if __name__ == "__main__":
    main()
