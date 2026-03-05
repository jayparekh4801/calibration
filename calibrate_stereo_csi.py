#!/usr/bin/env python3
"""
Stereo Camera Calibration Script for Jetson CSI Cameras
Calibrates sensor-id=2 (left) and sensor-id=3 (right) together and saves
stereo_calibration.npz for use in depth estimation (Task 3).

Usage:
    python3 calibrate_stereo_csi.py [--cols 9] [--rows 6] [--square 0.025]

Controls:
    s  — capture stereo pair (when checkerboard visible in both frames)
    q  — quit and run calibration (requires 20+ valid pairs)
    ESC — abort without saving
"""

import cv2
import numpy as np
import sys
import argparse
import time
from pathlib import Path

# ─── Configuration ────────────────────────────────────────────────────────────

CAPTURE_W, CAPTURE_H = 1920, 1080   # sensor capture resolution
DISPLAY_W, DISPLAY_H = 640, 640     # display resolution (same as predict_norfair_csi.py)
FRAMERATE            = 30
FLIP_METHOD          = 0

MIN_PAIRS            = 20           # minimum valid stereo pairs before calibration
OUTPUT_FILE          = "stereo_calibration.npz"

# ─── GStreamer pipeline ────────────────────────────────────────────────────────

def gstreamer_pipeline(sensor_id: int) -> str:
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={CAPTURE_W}, height={CAPTURE_H}, "
        f"format=NV12, framerate={FRAMERATE}/1 ! "
        f"nvvidconv flip-method={FLIP_METHOD} ! "
        f"video/x-raw, width={CAPTURE_W}, height={CAPTURE_H}, format=BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=BGR ! "
        f"appsink drop=true sync=false"
    )

# ─── Helpers ──────────────────────────────────────────────────────────────────

def open_camera(sensor_id: int) -> cv2.VideoCapture:
    pipeline = gstreamer_pipeline(sensor_id)
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera sensor-id={sensor_id}")
        print(f"        Pipeline: {pipeline}")
        sys.exit(1)
    print(f"[OK] Opened camera sensor-id={sensor_id}")
    return cap


def resize_for_display(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (DISPLAY_W, DISPLAY_H))


def draw_overlay(frame: np.ndarray, label: str, found: bool, count: int) -> np.ndarray:
    """Draw status overlay on a display frame."""
    vis = frame.copy()
    color = (0, 255, 0) if found else (0, 0, 255)
    status = "FOUND" if found else "NOT FOUND"
    cv2.putText(vis, f"{label}  {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(vis, f"Pairs: {count}/{MIN_PAIRS}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(vis, "s=capture  q=calibrate  ESC=abort", (10, DISPLAY_H - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return vis


def find_corners(frame_gray: np.ndarray, board_size: tuple):
    """
    Run findChessboardCorners + cornerSubPix.
    Returns (found: bool, corners: np.ndarray | None).
    """
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH |
             cv2.CALIB_CB_NORMALIZE_IMAGE |
             cv2.CALIB_CB_FAST_CHECK)
    found, corners = cv2.findChessboardCorners(frame_gray, board_size, flags)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(frame_gray, corners, (11, 11), (-1, -1), criteria)
    return found, corners


def reprojection_error(obj_pts, img_pts, rvecs, tvecs, K, D) -> float:
    total_err, total_pts = 0.0, 0
    for op, ip, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, D)
        err = cv2.norm(ip, proj, cv2.NORM_L2)
        total_err += err ** 2
        total_pts += len(op)
    return float(np.sqrt(total_err / total_pts))

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stereo CSI camera calibration for Jetson")
    parser.add_argument("--cols",   type=int,   default=9,    help="Inner corners per row (default 9)")
    parser.add_argument("--rows",   type=int,   default=6,    help="Inner corners per column (default 6)")
    parser.add_argument("--square", type=float, default=0.025,help="Square size in metres (default 0.025)")
    args = parser.parse_args()

    board_size  = (args.cols, args.rows)
    square_size = args.square

    print("=" * 60)
    print("  Stereo CSI Camera Calibration")
    print(f"  Board : {board_size[0]}×{board_size[1]} inner corners")
    print(f"  Square: {square_size*100:.1f} cm")
    print(f"  Target: {MIN_PAIRS}+ valid stereo pairs")
    print("=" * 60)

    # 3-D object points for one board view
    objp = np.zeros((board_size[0] * board_size[1], 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp *= square_size

    # ── Open cameras ──────────────────────────────────────────────────────────
    cap_left  = open_camera(2)
    cap_right = open_camera(3)

    obj_points  = []   # 3-D points (same for both cameras)
    img_pts_L   = []   # 2-D points left
    img_pts_R   = []   # 2-D points right
    valid_count = 0
    last_capture_time = 0.0
    CAPTURE_COOLDOWN  = 1.0   # seconds between captures to avoid duplicates

    print("\n[INFO] Press  s  to capture a stereo pair,  q  to calibrate,  ESC  to abort.")
    print(f"[INFO] Capture resolution : {CAPTURE_W}×{CAPTURE_H}")
    print(f"[INFO] Display resolution : {DISPLAY_W}×{DISPLAY_H}\n")

    while True:
        ret_l, frame_l = cap_left.read()
        ret_r, frame_r = cap_right.read()

        if not ret_l or not ret_r:
            print("[WARN] Frame grab failed — retrying …")
            time.sleep(0.05)
            continue

        gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

        found_l, corners_l = find_corners(gray_l, board_size)
        found_r, corners_r = find_corners(gray_r, board_size)

        # Draw corners on display copies
        disp_l = resize_for_display(frame_l.copy())
        disp_r = resize_for_display(frame_r.copy())

        if found_l:
            scale = DISPLAY_W / CAPTURE_W
            scaled = (corners_l * scale).astype(np.float32)
            cv2.drawChessboardCorners(disp_l, board_size, scaled, found_l)
        if found_r:
            scale = DISPLAY_W / CAPTURE_W
            scaled = (corners_r * scale).astype(np.float32)
            cv2.drawChessboardCorners(disp_r, board_size, scaled, found_r)

        disp_l = draw_overlay(disp_l, "LEFT  (id=2)", found_l, valid_count)
        disp_r = draw_overlay(disp_r, "RIGHT (id=3)", found_r, valid_count)

        combined = np.hstack([disp_l, disp_r])
        cv2.imshow("Stereo Calibration — LEFT | RIGHT", combined)

        key = cv2.waitKey(1) & 0xFF

        # ── Capture pair ──────────────────────────────────────────────────────
        if key == ord('s'):
            now = time.time()
            if now - last_capture_time < CAPTURE_COOLDOWN:
                print("[INFO] Cooldown — wait a moment before next capture.")
            elif found_l and found_r:
                obj_points.append(objp)
                img_pts_L.append(corners_l)
                img_pts_R.append(corners_r)
                valid_count += 1
                last_capture_time = now
                print(f"[CAPTURED] Pair #{valid_count:02d} stored.")
                # Visual flash feedback
                flash = combined.copy()
                cv2.rectangle(flash, (0, 0), (combined.shape[1], combined.shape[0]),
                              (0, 255, 0), 12)
                cv2.imshow("Stereo Calibration — LEFT | RIGHT", flash)
                cv2.waitKey(200)
            else:
                missing = []
                if not found_l: missing.append("LEFT")
                if not found_r: missing.append("RIGHT")
                print(f"[SKIP] Checkerboard not detected in: {', '.join(missing)}")

        # ── Quit / Calibrate ──────────────────────────────────────────────────
        elif key == ord('q'):
            if valid_count < MIN_PAIRS:
                print(f"[WARN] Only {valid_count} pairs collected. Need {MIN_PAIRS}. Keep capturing.")
            else:
                print(f"\n[INFO] {valid_count} pairs collected — starting calibration …")
                break

        # ── Abort ─────────────────────────────────────────────────────────────
        elif key == 27:   # ESC
            print("[ABORT] Calibration cancelled by user.")
            cap_left.release()
            cap_right.release()
            cv2.destroyAllWindows()
            sys.exit(0)

    cap_left.release()
    cap_right.release()
    cv2.destroyAllWindows()

    image_size = (CAPTURE_W, CAPTURE_H)   # calibrate at full sensor resolution

    # ── Per-camera intrinsic calibration ──────────────────────────────────────
    print("\n[STEP 1/4] Calibrating LEFT camera …")
    flags_mono = (cv2.CALIB_RATIONAL_MODEL)
    rms_l, K1, D1, rvecs_l, tvecs_l = cv2.calibrateCamera(
        obj_points, img_pts_L, image_size, None, None, flags=flags_mono)
    err_l = reprojection_error(obj_points, img_pts_L, rvecs_l, tvecs_l, K1, D1)
    print(f"         RMS={rms_l:.4f} px   reprojection={err_l:.4f} px")

    print("[STEP 2/4] Calibrating RIGHT camera …")
    rms_r, K2, D2, rvecs_r, tvecs_r = cv2.calibrateCamera(
        obj_points, img_pts_R, image_size, None, None, flags=flags_mono)
    err_r = reprojection_error(obj_points, img_pts_R, rvecs_r, tvecs_r, K2, D2)
    print(f"         RMS={rms_r:.4f} px   reprojection={err_r:.4f} px")

    # ── Stereo calibration ────────────────────────────────────────────────────
    print("[STEP 3/4] Running stereoCalibrate …")
    flags_stereo = (cv2.CALIB_FIX_INTRINSIC)   # keep intrinsics from mono step
    criteria_stereo = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    rms_stereo, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_points, img_pts_L, img_pts_R,
        K1, D1, K2, D2,
        image_size,
        criteria=criteria_stereo,
        flags=flags_stereo
    )
    print(f"         Stereo RMS = {rms_stereo:.4f} px")

    # ── Stereo rectification + undistort maps ─────────────────────────────────
    print("[STEP 4/4] Computing stereoRectify + undistort/rectify maps …")
    R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
        K1, D1, K2, D2,
        image_size, R, T,
        alpha=0,                  # crop to valid pixels only
        newImageSize=image_size
    )

    map1_x, map1_y = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1, image_size, cv2.CV_32FC1)
    map2_x, map2_y = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2, image_size, cv2.CV_32FC1)

    # ── Save ──────────────────────────────────────────────────────────────────
    np.savez_compressed(
        OUTPUT_FILE,
        K1=K1, D1=D1,
        K2=K2, D2=D2,
        R=R,   T=T,
        E=E,   F=F,
        R1=R1, R2=R2,
        P1=P1, P2=P2,
        Q=Q,
        map1_x=map1_x, map1_y=map1_y,
        map2_x=map2_x, map2_y=map2_y,
        roi_left=np.array(roi_l),
        roi_right=np.array(roi_r),
        image_size=np.array(image_size),
        num_pairs=np.array(valid_count)
    )

    # ── Report ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  CALIBRATION RESULTS")
    print("=" * 60)
    print(f"  Valid pairs used    : {valid_count}")
    print(f"  Left  mono RMS      : {rms_l:.4f} px")
    print(f"  Right mono RMS      : {rms_r:.4f} px")
    print(f"  Stereo RMS          : {rms_stereo:.4f} px")
    print()
    print("  Left  camera matrix (K1):")
    print(f"    fx={K1[0,0]:.2f}  fy={K1[1,1]:.2f}  cx={K1[0,2]:.2f}  cy={K1[1,2]:.2f}")
    print("  Right camera matrix (K2):")
    print(f"    fx={K2[0,0]:.2f}  fy={K2[1,1]:.2f}  cx={K2[0,2]:.2f}  cy={K2[1,2]:.2f}")
    print()
    baseline = float(np.linalg.norm(T))
    print(f"  Baseline            : {baseline*100:.2f} cm  ({baseline*1000:.1f} mm)")
    print()

    # Quality gate
    WARN_THRESHOLD = 1.0
    if rms_stereo < WARN_THRESHOLD:
        print(f"  ✅  Stereo RMS {rms_stereo:.4f} px < {WARN_THRESHOLD} px — calibration is GOOD.")
    else:
        print(f"  ⚠️  WARNING: Stereo RMS {rms_stereo:.4f} px >= {WARN_THRESHOLD} px!")
        print("      Depth estimates will be UNRELIABLE.")
        print("      Recommendations:")
        print("        • Use a flatter, more rigid checkerboard")
        print("        • Capture pairs at varied distances and angles")
        print("        • Ensure both cameras are in focus and well-lit")
        print("        • Recollect pairs and re-run calibration")

    print()
    print(f"  Saved → {Path(OUTPUT_FILE).resolve()}")
    print("=" * 60)

    # ── Quick visual verification ─────────────────────────────────────────────
    print("\n[INFO] Close the verification window to exit.")
    _show_rectification_preview(map1_x, map1_y, map2_x, map2_y, image_size)


def _show_rectification_preview(map1_x, map1_y, map2_x, map2_y, image_size):
    """
    Re-open both cameras briefly, remap one frame each, and draw horizontal
    epipolar lines to visually verify rectification quality.
    """
    cap_l = cv2.VideoCapture(gstreamer_pipeline(2), cv2.CAP_GSTREAMER)
    cap_r = cv2.VideoCapture(gstreamer_pipeline(3), cv2.CAP_GSTREAMER)

    if not cap_l.isOpened() or not cap_r.isOpened():
        print("[WARN] Could not re-open cameras for preview.")
        return

    for _ in range(10):   # skip a few frames for auto-exposure to settle
        cap_l.read(); cap_r.read()

    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    cap_l.release()
    cap_r.release()

    if not ret_l or not ret_r:
        print("[WARN] Could not grab preview frames.")
        return

    rect_l = cv2.remap(frame_l, map1_x, map1_y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, map2_x, map2_y, cv2.INTER_LINEAR)

    # Resize for display
    disp_l = cv2.resize(rect_l, (DISPLAY_W, DISPLAY_H))
    disp_r = cv2.resize(rect_r, (DISPLAY_W, DISPLAY_H))
    combined = np.hstack([disp_l, disp_r])

    # Draw horizontal epipolar lines (should pass through same features in both)
    for y in range(0, DISPLAY_H, 60):
        cv2.line(combined, (0, y), (DISPLAY_W * 2, y), (0, 255, 255), 1)

    cv2.putText(combined, "Rectification preview — epipolar lines should align",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(combined, "Press any key to exit",
                (10, DISPLAY_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Rectification Verification", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()