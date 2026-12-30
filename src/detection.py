
import os
from ultralytics import YOLO

YOLO_EPOCHS = 40

saved = "rice_yolov10n_final/weights/best.pt"

# Load saved YOLO model or train a new model
if os.path.exists(saved):

    yolo = YOLO(saved)

    print("Loaded saved YOLO model")

else:

    yolo = YOLO("yolov10n.pt")

    yolo.train(
        data="data.yaml",
        epochs=YOLO_EPOCHS,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        patience=10,
        project="runs",
        name="yolo",
        exist_ok=True
    )

    yolo = YOLO("runs/yolo/weights/best.pt")


# Validate YOLO model
m = yolo.val(
    data="data.yaml",
    imgsz=640,
    device=0
)

yolo_map50 = m.box.map50 * 100
yolo_p = m.box.mp * 100
yolo_r = m.box.mr * 100

print(
    f"YOLOv10n Precision {yolo_p:.2f}% "
    f"Recall {yolo_r:.2f}% "
    f"mAP@50 {yolo_map50:.2f}% "
    f"mAP@50-95 {m.box.map*100:.2f}%"
)
