
import numpy as np


def severity_percent(leaf_mask, boxes):

    lesion = np.zeros_like(leaf_mask)

    for x1, y1, x2, y2 in boxes:

        lesion[
            int(y1):int(y2),
            int(x1):int(x2)
        ] = 1

    lesion = lesion & leaf_mask

    return float(
        lesion.sum() / max(leaf_mask.sum(), 1) * 100
    )


def severity_level(p):

    return (
        "None" if p < 1
        else "Mild" if p < 10
        else "Moderate" if p < 30
        else "Severe"
    )
