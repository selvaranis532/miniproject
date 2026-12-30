
import cv2

def preprocess(img_bgr, size=640):

    img = cv2.resize(img_bgr, (size, size))

    img = cv2.fastNlMeansDenoisingColored(
        img, None, 3, 3, 7, 21
    )

    return img


print("Preprocessing ready")
