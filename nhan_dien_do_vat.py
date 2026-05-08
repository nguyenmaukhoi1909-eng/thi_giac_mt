import argparse
import os
from collections import Counter
from typing import Optional

import cv2
from ultralytics import YOLO

# 80 loại đối tượng COCO
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "cat",
    "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush", "wig", "sunglasses"
]


def print_coco_classes() -> None:
    """In danh sach 80 loai do vat co the nhan dien"""
    print("\n" + "="*60)
    print("80 LOAI DO VAT CAN BE NHAN DIEN (COCO Dataset)")
    print("="*60)
    for i, cls in enumerate(COCO_CLASSES, 1):
        print(f"{i:2d}. {cls}")
    print("="*60 + "\n")


def get_model_path(size: str) -> str:
    """Tra ve duong dan weight tuong ung voi size"""
    models = {
        "n": "yolov8n.pt",  # nano - nhanh nhat, sai hon
        "s": "yolov8s.pt",  # small
        "m": "yolov8m.pt",  # medium - toi dung, can bang
        "l": "yolov8l.pt",  # large - chinh xac hon, cham hon
        "x": "yolov8x.pt",  # xlarge - chinh xac nhat, cham nhat
    }
    return models.get(size, "yolov8m.pt")


def detect_in_webcam(
    model: YOLO,
    conf_threshold: float,
    camera_index: int,
    imgsz: int,
    iou_threshold: float,
    max_det: int,
) -> None:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Khong mo duoc webcam")

    print("Nhan q de thoat webcam.")
    prev_time = cv2.getTickCount()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            max_det=max_det,
            verbose=False,
        )[0]

        boxes = result.boxes
        class_counter = Counter()

        if boxes is not None:
            names = result.names
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                label = names.get(cls_id, str(cls_id))
                class_counter[label] += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 230, 120), 2)
                text = f"{label}: {conf:.2f}"
                cv2.putText(frame, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        curr_time = cv2.getTickCount()
        fps = cv2.getTickFrequency() / max(1.0, (curr_time - prev_time))
        prev_time = curr_time

        if class_counter:
            short = [f"{k}:{v}" for k, v in class_counter.most_common(6)]
            status = "Objects: " + ", ".join(short)
        else:
            status = "Objects: none"

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 120), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 255, 180), 2)

        cv2.imshow("Nhan dien do vat webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def train_custom_model(
    data_yaml: str,
    base_weights: str,
    epochs: int,
    imgsz: int,
    batch: int,
    project_dir: str,
) -> Optional[str]:
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Khong tim thay file dataset yaml: {data_yaml}")

    model = YOLO(base_weights)
    result = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project_dir,
        name="custom_object_detector",
    )

    best_weight = getattr(result, "save_dir", None)
    if best_weight:
        final_path = os.path.join(str(best_weight), "weights", "best.pt")
        if os.path.exists(final_path):
            return final_path
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Nhan dien nhieu do vat (80 loai COCO) realtime bang YOLO + webcam")
    parser.add_argument("--camera", type=int, default=0, help="Chi so webcam (mac dinh: 0)")
    parser.add_argument("--conf", type=float, default=0.35, help="Nguong do tin cay (mac dinh: 0.35)")
    parser.add_argument("--iou", type=float, default=0.45, help="Nguong NMS IoU (mac dinh: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kich thuoc anh vao YOLO (mac dinh: 640)")
    parser.add_argument("--max-det", type=int, default=100, help="So object toi da moi frame")
    parser.add_argument("--size", type=str, default="m", choices=["n", "s", "m", "l", "x"],
                        help="Model size (n=nano nhanh, m=medium can bang, l=large chinh xac, x=xlarge, mac dinh: m)")
    parser.add_argument("--list-classes", action="store_true", help="In danh sach 80 loai do vat COCO roi thoat")
    parser.add_argument("--weights", type=str, default="", help="Duong dan weight custom (neu khong dung COCO)")

    # Optional training mode
    parser.add_argument("--train", action="store_true", help="Bat fine-tune tren dataset rieng")
    parser.add_argument("--data", type=str, default="", help="Duong dan file data.yaml cho train")
    parser.add_argument("--epochs", type=int, default=50, help="So epoch train")
    parser.add_argument("--batch", type=int, default=16, help="Batch size train")
    parser.add_argument("--project", type=str, default="runs", help="Thu muc ket qua train")

    args = parser.parse_args()

    # Hien thi danh sach loai do vat
    if args.list_classes:
        print_coco_classes()
        return

    if args.train:
        if not args.data:
            raise ValueError("Can truyen --data <duong_dan_data.yaml> khi dung --train")
        best = train_custom_model(
            data_yaml=args.data,
            base_weights=args.weights or get_model_path(args.size),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            project_dir=args.project,
        )
        if best:
            print(f"Train xong. Best weights: {best}")
        else:
            print("Train xong. Khong tim thay best.pt, kiem tra thu muc runs.")
        return

    # Chon model tuong ung voi size
    weight_path = args.weights or get_model_path(args.size)
    print(f"Dang tai model: {weight_path}")
    model = YOLO(weight_path)
    print(f"Model tai xong. Co the nhan dien {len(COCO_CLASSES)} loai do vat.")
    
    detect_in_webcam(
        model=model,
        conf_threshold=args.conf,
        camera_index=args.camera,
        imgsz=args.imgsz,
        iou_threshold=args.iou,
        max_det=args.max_det,
    )


if __name__ == "__main__":
    main()
