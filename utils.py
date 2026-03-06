# utils.py
import numpy as np

def normalize_landmarks(landmarks):
    """
    Convert MediaPipe landmarks to a normalized flat vector.
    landmarks: list of 21 landmark objects (each with x,y,z normalized by image size).
    Returns a list of 63 floats: [x0,y0,z0, x1,y1,z1, ... x20,y20,z20]
    """
    xs = [p.x for p in landmarks]
    ys = [p.y for p in landmarks]

    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)

    scale = max(maxx - minx, maxy - miny)
    if scale == 0:
        scale = 1e-6

    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y

    vec = []
    for p in landmarks:
        nx = (p.x - wrist_x) / scale
        ny = (p.y - wrist_y) / scale
        nz = p.z / scale
        vec.extend([nx, ny, nz])

    return vec
