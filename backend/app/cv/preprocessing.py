"""Image/tensor validation, normalization, and safe decoding for 192x192x2 IR storm inputs."""

import io
import struct
import zlib
from typing import Any

import numpy as np
from scipy.ndimage import zoom

from app.core.exceptions import ValidationError

EXPECTED_HEIGHT = 192
EXPECTED_WIDTH = 192
EXPECTED_CHANNELS = 2
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

# SEVIR GOES-16 IR scaling: stored as int16 scaled by 100 (degrees C * 100)
IR069_MEAN_C = -40.0
IR069_STD_C = 18.0
IR107_MEAN_C = -25.0
IR107_STD_C = 25.0


def normalize_sevir_ir_pair(ir069: np.ndarray, ir107: np.ndarray) -> np.ndarray:
    """
    Normalize SEVIR ir069 and ir107 frames into a (2, 192, 192) float32 tensor.

    Handles raw int16 (*0.01 °C) or already-scaled float arrays safely without fabricating NaNs.
    """
    c0 = np.asarray(ir069, dtype=np.float32)
    c1 = np.asarray(ir107, dtype=np.float32)

    if c0.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH) or c1.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH):
        raise ValidationError(
            f"Expected IR channels of shape ({EXPECTED_HEIGHT}, {EXPECTED_WIDTH}); "
            f"got {c0.shape} and {c1.shape}."
        )

    if not np.isfinite(c0).all() or not np.isfinite(c1).all():
        raise ValidationError("Input IR arrays contain NaN or Inf values.")

    # Convert SEVIR int16*100 values to °C if magnitude indicates scaled integer storage
    if np.max(np.abs(c0)) > 150.0:
        c0 = c0 * 0.01
    if np.max(np.abs(c1)) > 150.0:
        c1 = c1 * 0.01

    n0 = np.clip((c0 - IR069_MEAN_C) / IR069_STD_C, -4.0, 4.0)
    n1 = np.clip((c1 - IR107_MEAN_C) / IR107_STD_C, -4.0, 4.0)
    return np.stack([n0, n1], axis=0).astype(np.float32)


def _decode_png_bytes_stdlib(raw: bytes) -> np.ndarray:
    """Decode an uncompressed/zlib-compressed 8-bit PNG into a (H, W, C) uint8 array."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValidationError("Corrupted or invalid PNG signature.")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []

    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunk_type = raw[pos + 4 : pos + 8]
        chunk_data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk_data[:10])
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width <= 0 or height <= 0 or bit_depth != 8:
        raise ValidationError("PNG must be 8-bit with valid dimensions.")

    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValidationError(f"Unsupported PNG color type: {color_type}.")
    channels = channels_map[color_type]

    try:
        decompressed = zlib.decompress(b"".join(idat_chunks))
    except zlib.error as exc:
        raise ValidationError("Corrupted PNG image stream.") from exc

    stride = width * channels
    expected_len = height * (stride + 1)
    if len(decompressed) < expected_len:
        raise ValidationError("Truncated PNG pixel data.")

    out = np.zeros((height, width, channels), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(height):
        row_start = y * (stride + 1)
        filt = decompressed[row_start]
        scan = np.frombuffer(decompressed[row_start + 1 : row_start + 1 + stride], dtype=np.uint8).copy()
        if filt == 1:
            for i in range(channels, stride):
                scan[i] = (int(scan[i]) + int(scan[i - channels])) & 0xFF
        elif filt == 2:
            scan = ((scan.astype(np.int32) + prev.astype(np.int32)) & 0xFF).astype(np.uint8)
        elif filt == 3:
            for i in range(stride):
                left = int(scan[i - channels]) if i >= channels else 0
                scan[i] = (int(scan[i]) + ((left + int(prev[i])) // 2)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                a = int(scan[i - channels]) if i >= channels else 0
                b = int(prev[i])
                c = int(prev[i - channels]) if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                scan[i] = (int(scan[i]) + pr) & 0xFF
        prev = scan
        out[y] = scan.reshape(width, channels)
    return out


def load_and_preprocess_upload(filename: str, content: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Validate uploaded .npz, .npy, or .png file and return a normalized (2, 192, 192) float32 tensor.
    """
    if not content:
        raise ValidationError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValidationError(f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES} bytes).")

    lower = filename.lower()
    if lower.endswith(".npz"):
        try:
            archive = np.load(io.BytesIO(content), allow_pickle=False)
        except Exception as exc:
            raise ValidationError("Corrupted or invalid .npz archive.") from exc
        if "ir069" in archive and "ir107" in archive:
            tensor = normalize_sevir_ir_pair(archive["ir069"], archive["ir107"])
            return tensor, {"format": "npz", "original_shape": list(archive["ir069"].shape), "channels": ["ir069", "ir107"]}
        if "image" in archive:
            arr = archive["image"]
        else:
            raise ValidationError(".npz archive must contain 'ir069' & 'ir107' arrays (or 'image').")
    elif lower.endswith(".npy"):
        try:
            arr = np.load(io.BytesIO(content), allow_pickle=False)
        except Exception as exc:
            raise ValidationError("Corrupted or invalid .npy file.") from exc
    elif lower.endswith(".png"):
        arr = _decode_png_bytes_stdlib(content)
    else:
        raise ValidationError("Unsupported file type. Accepted formats: .npz, .npy, .png.")

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValidationError(f"Expected 3D image/tensor, got shape {arr.shape}.")

    # Normalize layout to (C, H, W)
    if arr.shape[0] in (2, 3, 4) and arr.shape[1] >= 32:
        c_first = arr
    elif arr.shape[2] in (2, 3, 4):
        c_first = np.transpose(arr, (2, 0, 1))
    else:
        raise ValidationError(
            f"Input must have at least 2 channels (ir069, ir107); got shape {arr.shape}."
        )

    if c_first.shape[0] < EXPECTED_CHANNELS:
        raise ValidationError(f"Expected {EXPECTED_CHANNELS} channels, got {c_first.shape[0]}.")

    c0, c1 = c_first[0], c_first[1]
    if c0.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH):
        zoom_y = EXPECTED_HEIGHT / c0.shape[0]
        zoom_x = EXPECTED_WIDTH / c0.shape[1]
        c0 = zoom(c0, (zoom_y, zoom_x), order=1)
        c1 = zoom(c1, (zoom_y, zoom_x), order=1)

    if lower.endswith(".png"):
        # Map uint8 [0..255] brightness image into standardized [-2, +2] range
        if not np.isfinite(c0).all() or not np.isfinite(c1).all():
            raise ValidationError("Image contains invalid numeric values.")
        n0 = (c0 / 255.0 - 0.5) * 4.0
        n1 = (c1 / 255.0 - 0.5) * 4.0
        tensor = np.stack([n0, n1], axis=0).astype(np.float32)
    else:
        tensor = normalize_sevir_ir_pair(c0, c1)

    return tensor, {
        "format": lower.rsplit(".", 1)[-1],
        "original_shape": list(arr.shape),
        "channels": ["ir069", "ir107"],
    }
