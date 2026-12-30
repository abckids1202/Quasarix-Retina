"""Canonical RGB-to-CHW float32 contract for Android parity."""
import hashlib

import numpy as np

def tensor_sha256(rgb):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.shape != (384,384,3):
        raise ValueError("Expected 384x384 RGB.")
    chw = (rgb.transpose(2,0,1).astype(np.float32) / 127.5 - 1).astype("<f4")
    return hashlib.sha256(chw.tobytes(order="C")).hexdigest()

def synthetic_rgb():
    yy,xx=np.indices((384,384))
    return {"black":np.zeros((384,384,3),np.uint8),"white":np.full((384,384,3),255,np.uint8),
        "rgb-ramp":np.stack((xx%256,yy%256,(xx+yy)%256),axis=2).astype(np.uint8)}
