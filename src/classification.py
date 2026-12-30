
import os
import random
import torch
import torch.nn as nn
import torchvision

from PIL import Image
from torchvision import transforms as T
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

# --------------------------------------------------
# 1. DATASET SETTINGS - CHANGE THESE TWO VALUES
# --------------------------------------------------

DST = r"Rice-Leaf-Disease"  # Folder containing images and labels

names = [
    "CLASS_NAME_0",
    "CLASS_NAME_1",
    "CLASS_NAME_2"
]  # Replace with exact names from data.yaml, in ID order

CLS = "cls"

CLS_EPOCHS = 12
CROPS_TRAIN = 1500
CROPS_VAL = 300

# --------------------------------------------------
# 2. DEVICE SETTINGS
# --------------------------------------------------

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", dev)

# --------------------------------------------------
# 3. CREATE IMAGE CROPS FROM YOLO LABELS
# --------------------------------------------------

def make_crops(split, cap):

    img_dir = os.path.join(DST, "images", split)
    lbl_dir = os.path.join(DST, "labels", split)

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image folder not found: {img_dir}")

    if not os.path.isdir(lbl_dir):
        raise FileNotFoundError(f"Label folder not found: {lbl_dir}")

    stem2path = {
        os.path.splitext(f)[0]: os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    }

    files = sorted(os.listdir(lbl_dir))
    random.Random(0).shuffle(files)

    cnt = [0] * len(names)

    for lf in files:

        if not lf.endswith(".txt"):
            continue

        ip = stem2path.get(os.path.splitext(lf)[0])

        if ip is None:
            continue

        im = None

        with open(os.path.join(lbl_dir, lf), "r") as f:

            for line in f:

                p = line.split()

                if len(p) < 5:
                    continue

                c = int(p[0])

                if c < 0 or c >= len(names):
                    continue

                if cnt[c] >= cap:
                    continue

                v = list(map(float, p[1:]))

                if len(v) == 4:
                    cx, cy, w, h = v
                else:
                    xs, ys = v[0::2], v[1::2]

                    cx = (min(xs) + max(xs)) / 2
                    cy = (min(ys) + max(ys)) / 2
                    w = max(xs) - min(xs)
                    h = max(ys) - min(ys)

                if im is None:
                    im = Image.open(ip).convert("RGB")

                W, H = im.size

                x1 = max(0, int((cx - w * 0.6) * W))
                y1 = max(0, int((cy - h * 0.6) * H))

                x2 = min(W, int((cx + w * 0.6) * W))
                y2 = min(H, int((cy + h * 0.6) * H))

                if x2 - x1 < 20 or y2 - y1 < 20:
                    continue

                d = os.path.join(CLS, split, names[c])
                os.makedirs(d, exist_ok=True)

                crop_path = os.path.join(
                    d, f"{cnt[c]}_{os.path.basename(ip)}.jpg"
                )

                im.crop((x1, y1, x2, y2)).save(crop_path)

                cnt[c] += 1

        if all(x >= cap for x in cnt):
            break

    print(split, dict(zip(names, cnt)))


# --------------------------------------------------
# 4. GENERATE CROPS
# --------------------------------------------------

if not (
    os.path.isdir(os.path.join(CLS, "train")) and
    os.path.isdir(os.path.join(CLS, "val"))
):
    make_crops("train", CROPS_TRAIN)
    make_crops("val", CROPS_VAL)


# --------------------------------------------------
# 5. IMAGE TRANSFORMATIONS
# --------------------------------------------------

tf_tr = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(0.2, 0.2, 0.2),
    T.ToTensor(),
    T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

tf_va = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 6. LOAD DATASETS
# --------------------------------------------------

tr_ds = torchvision.datasets.ImageFolder(
    os.path.join(CLS, "train"), tf_tr
)

va_ds = torchvision.datasets.ImageFolder(
    os.path.join(CLS, "val"), tf_va
)

if len(tr_ds) == 0 or len(va_ds) == 0:
    raise ValueError("Training or validation crop folder is empty.")

cls_names = tr_ds.classes

if tr_ds.classes != va_ds.classes:
    raise ValueError("Training and validation class folders do not match.")

tr_dl = DataLoader(
    tr_ds, batch_size=32, shuffle=True, num_workers=0
)

va_dl = DataLoader(
    va_ds, batch_size=64, shuffle=False, num_workers=0
)


# --------------------------------------------------
# 7. LOAD EFFICIENTNET-B0
# --------------------------------------------------

effnet = torchvision.models.efficientnet_b0(
    weights="DEFAULT"
)

effnet.classifier[1] = nn.Linear(
    1280, len(cls_names)
)

effnet = effnet.to(dev)

opt = torch.optim.AdamW(
    effnet.parameters(), lr=0.0005
)

loss_fn = nn.CrossEntropyLoss()


# --------------------------------------------------
# 8. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate():

    effnet.eval()
    ok = 0
    n = 0

    with torch.no_grad():

        for x, y in va_dl:

            x = x.to(dev)

            predictions = effnet(x).argmax(1).cpu()

            ok += (predictions == y).sum().item()
            n += len(y)

    return ok / n * 100 if n > 0 else 0


# --------------------------------------------------
# 9. TRAIN EFFICIENTNET-B0
# --------------------------------------------------

for ep in range(CLS_EPOCHS):

    effnet.train()
    total_loss = 0

    for x, y in tr_dl:

        x = x.to(dev)
        y = y.to(dev)

        opt.zero_grad()

        output = effnet(x)
        loss = loss_fn(output, y)

        loss.backward()
        opt.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(tr_dl)

    print(
        f"Epoch {ep+1}/{CLS_EPOCHS} "
        f"loss {avg_loss:.3f} "
        f"val accuracy {evaluate():.2f}%"
    )


# --------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------

cls_acc = evaluate()

torch.save(
    {
        "state": effnet.state_dict(),
        "classes": cls_names
    },
    "efficientnet.pt"
)

print(
    "EfficientNet-B0 final accuracy: %.2f%%" % cls_acc
)


# --------------------------------------------------
# 11. CLASSIFICATION REPORT
# --------------------------------------------------

effnet.eval()

yt, yp = [], []

with torch.no_grad():

    for x, y in va_dl:

        predictions = effnet(x.to(dev)).argmax(1).cpu()

        yp += predictions.tolist()
        yt += y.tolist()

print(
    classification_report(
        yt,
        yp,
        labels=list(range(len(cls_names))),
        target_names=cls_names,
        zero_division=0
    )
)
