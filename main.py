import ctypes
import os
import time
import cv2
import numpy as np

# --- 1. Load Compiled C Library ---
script_dir = os.path.dirname(os.path.abspath(__file__))
lib_name = "motion_tracker.dll" if os.name == "nt" else "motion_tracker.so"
lib_path = os.path.join(script_dir, lib_name)

if not os.path.exists(lib_path):
    raise FileNotFoundError(f"Compiled C library not found at: {lib_path}")

c_lib = ctypes.CDLL(lib_path)

c_lib.setup_vision_model.argtypes = [ctypes.c_int, ctypes.c_int]
c_lib.setup_vision_model.restype = None

c_lib.free_vision_model.argtypes = []
c_lib.free_vision_model.restype = None

c_lib.detect_motion_in_frame.argtypes = [
    ctypes.POINTER(ctypes.c_ubyte),  # unsigned char *bgr_frame
    ctypes.c_int,                    # int width
    ctypes.c_int,                    # int height
    ctypes.c_int,                    # int threshold
    ctypes.c_int,                    # int alpha_percent
    ctypes.c_int                     # int min_pixels
]
c_lib.detect_motion_in_frame.restype = ctypes.c_int

# --- 2. Parameters ---
CAMERA_INDEX = 0
FRAME_WIDTH = 500
DIFF_THRESHOLD = 25      # Increase (e.g., 30-35) if lighting/noise still triggers; decrease (15-20) for slower motion
ALPHA_PERCENT = 5        # Retained for C API compatibility
MIN_MOTION_PIXELS = 400  # Minimum filtered pixels required to draw the box

# --- 3. Start Synchronous Camera Capture ---
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f"Could not open camera index {CAMERA_INDEX}")

# Keep internal frame queue minimal so we always process the latest frame
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

try:
    # Actively pull frames during warm-up so camera auto-exposure stabilizes
    print("[INFO] Warming up camera...")
    sample = None
    warmup_end = time.time() + 2.0
    while time.time() < warmup_end:
        ret, frm = cap.read()
        if ret and frm is not None:
            sample = frm

    if sample is None:
        raise RuntimeError("Failed to read initial frame from camera.")

    orig_h, orig_w = sample.shape[:2]
    width = FRAME_WIDTH
    height = max(3, int(orig_h * (FRAME_WIDTH / float(orig_w))))

    c_lib.setup_vision_model(width, height)
    print(f"[INFO] Tracking started ({width}x{height}). Press 'r' to reset, 'q' to quit.")

    while True:
        # Blocks until a genuinely fresh frame arrives from the camera
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Empty frame received; exiting.")
            break

        # Enforce exact dimensions and C-contiguous uint8 BGR memory layout
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        frame = np.ascontiguousarray(frame, dtype=np.uint8)

        frame_ptr = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))

        c_lib.detect_motion_in_frame(
            frame_ptr,
            width,
            height,
            DIFF_THRESHOLD,
            ALPHA_PERCENT,
            MIN_MOTION_PIXELS
        )

        cv2.imshow("Camera Output", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            c_lib.setup_vision_model(width, height)
            print("[INFO] Vision model reset.")

finally:
    c_lib.free_vision_model()
    cap.release()
    cv2.destroyAllWindows()