# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Optional post-upscale color matching shared by both Forge panels."""

import cv2
import numpy as np
from PIL import Image, ImageOps

METHODS = ("None", "LAB Histogram", "Wavelet", "AdaIN")


def method_name(value):
    """Translate legacy checkbox values from PNG metadata and API calls."""
    if value in METHODS:
        return value
    return "LAB Histogram" if str(value).lower() == "true" else "None"


def correct(source, result, method, strength):
    """Blend the selected correction with the unmodified RGB restoration."""
    method = method_name(method)
    amount = max(0.0, min(1.0, float(strength) / 100))
    if method == "None" or amount == 0:
        return result
    source = source.convert("RGB")
    if method == "LAB Histogram":
        from modules.processing import apply_color_correction

        target = cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2LAB)
        matched = apply_color_correction(target, result)
    else:
        x = np.asarray(result, dtype=np.float32)
        ref = ImageOps.fit(source, result.size, method=Image.Resampling.BICUBIC)
        if method == "Wavelet":
            # Five dilated binomial filters isolate the low-frequency RGB difference.
            delta = np.asarray(ref, dtype=np.float32) - x
            for step in (1, 2, 4, 8, 16):
                kernel = np.zeros(2 * step + 1, dtype=np.float32)
                kernel[::step] = (0.25, 0.5, 0.25)
                delta = cv2.sepFilter2D(delta, -1, kernel, kernel, borderType=cv2.BORDER_REPLICATE)
            x += delta
        else:
            mean, std = cv2.meanStdDev(x)
            target_mean, target_std = cv2.meanStdDev(np.asarray(ref))
            x -= mean.ravel()
            x *= (target_std / np.maximum(std, 1e-6)).ravel()
            x += target_mean.ravel()
        matched = Image.fromarray(np.rint(np.clip(x, 0, 255)).astype(np.uint8))
    return matched if amount == 1 else Image.blend(result, matched, amount)
