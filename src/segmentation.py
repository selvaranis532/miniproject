
import cv2
import numpy as np
from ultralytics import SAM

# Load SAM model
sam = SAM("sam_b.pt")


def segment_leaf(img_bgr):

    h, w = img_bgr.shape[:2]

    r = sam.predict(
        img_bgr,
        points=[[w//2, h//2]],
        labels=[1],
        verbose=False
    )[0]

    mask = r.masks.data[0].cpu().numpy().astype(np.uint8)

    mask = cv2.resize(
        mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    if mask.mean() < 0.05:
        # SAM missed the leaf -> use whole image
        mask = np.ones((h, w), np.uint8)

    return mask
