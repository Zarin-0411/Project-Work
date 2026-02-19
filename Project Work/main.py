import argparse
from pathlib import Path
import sys
import math

# Optional: ensure project root is on sys.path if someone runs this from another working dir
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---- Imports from your packages ----
from calibration.calibrate import run_calibration
from calibration.io import load_calibration
from perception.detect import detect_colored_objects, annotate
from perception.geometry import uv_to_XY
from robot.mock import MockRobot
# For lab (real robot):
# from robot.mg400 import MG400

def estimate_mm_per_px(H, uv, uv_to_XY):
    """Estimate local mm/px by sampling +5 px horizontally/vertically around uv."""
    u, v = uv
    (x0, y0) = uv_to_XY(H, (u, v))
    (x1, y1) = uv_to_XY(H, (u + 5, v))
    (x2, y2) = uv_to_XY(H, (u, v + 5))
    sx = math.hypot(x1 - x0, y1 - y0) / 5.0
    sy = math.hypot(x2 - x0, y2 - y0) / 5.0
    return (sx + sy) / 2.0

def do_calibrate(args: argparse.Namespace):
    run_calibration(args.image, args.out)

def do_detect(args: argparse.Namespace):
    """
    Loads calibration, detects objects in the image, maps (u,v)->(X,Y),
    applies optional world-area filter (mm²), saves overlay, and optionally executes pick&place.
    """
    import cv2

    # Load calibration
    H, meta = load_calibration(args.calib)

    # Load image or capture from camera
    img = None
    if getattr(args, "camera", None) is not None:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print("[ERROR] Camera capture failed.")
            return
        img = frame
        img_path = f"[camera {args.camera}]"
    else:
        img_path = args.image
        img = cv2.imread(img_path)

    if img is None:
        print(f"[ERROR] Could not load image: {img_path}")
        return

    # Detection
    color = None if (args.color is None or args.color.lower() == "any") else args.color.lower()
    detections = detect_colored_objects(img, color=color, return_masks=True)

    # Optional shape filter
    if args.shape:
        detections = [d for d in detections if d.get("shape") == args.shape.lower()]

    # -------- Optional world-area (mm²) filter: strongly reject background blobs --------
    WORLD_SIZE_FILTER = True
    # Set to your tile size band: e.g., 30x30 mm = 900 mm² → allow [600..1600]
    MIN_AREA_MM2 = 600.0
    MAX_AREA_MM2 = 1600.0

    if WORLD_SIZE_FILTER and len(detections) > 0:
        import cv2 as _cv2
        keep = []
        for d in detections:
            u, v = d["uv"]
            cnt = d.get("cnt")
            if cnt is None:
                continue
            area_px = _cv2.contourArea(cnt)
            mm_per_px = estimate_mm_per_px(H, (u, v), uv_to_XY)
            area_mm2 = area_px * (mm_per_px ** 2)
            if MIN_AREA_MM2 <= area_mm2 <= MAX_AREA_MM2:
                d["area_mm2"] = area_mm2
                keep.append(d)
        detections = keep

    # Status
    if len(detections) == 0:
        print("[STATUS] no target found")
    else:
        print(f"[STATUS] {len(detections)} target(s) found")

    # Map (u,v)->(X,Y) and print
    for d in detections:
        u, v = d["uv"]
        X, Y = uv_to_XY(H, (u, v))
        d["XY"] = (X, Y)
        shape = d.get("shape")
        shape_str = f", shape={shape}" if shape else ""
        area_info = f", ~area={d.get('area_mm2', 0):.0f}mm^2" if "area_mm2" in d else ""
        print(f"Target: (u,v)=({u},{v})  ->  (X,Y)=({X:.1f},{Y:.1f})  color={d['color']}{shape_str}{area_info}")

    # Save overlay
    vis = annotate(img, detections, H=H, uv_to_XY=uv_to_XY)
    out_path = Path("data/outputs/overlay.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    print(f"[OK] Saved overlay to {out_path}")

    # Execute (Mock by default)
    if args.mode == "execute":
        robot = MockRobot()
        # In lab (real):
        # robot = MG400(ip='YOUR_IP', port=YOUR_PORT, v=30, a=30, z_safe=120.0, z_pick=60.0)

        robot.connect()

        # Optional per-color bins
        place_map = {
            'red':    (200, 100),
            'yellow': (220, 100),
            'orange': (240, 100),
            'green':  (260, 100),
            'blue':   (280, 100),
            'purple': (300, 100),
        }
        default_drop = (200, 150)

        for d in detections:
            X, Y = d["XY"]
            robot.movej(X, Y, 120)
            robot.movej(X, Y, 60)
            robot.suction_on()
            robot.movej(X, Y, 120)

            px, py = place_map.get(d['color'], default_drop)
            robot.movej(px, py, 120)
            robot.movej(px, py, 60)
            robot.suction_off()
            robot.movej(px, py, 120)

        robot.disconnect()

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Vision-guided pick & place CLI (calibrate / detect / execute)"
    )
    sub = ap.add_subparsers(dest="cmd", metavar="<command>")

    # calibrate
    ap_cal = sub.add_parser("calibrate", help="Run calibration tool")
    ap_cal.add_argument("--image", default="data/images/calib_image.jpeg",
                        help="Path to calibration image")
    ap_cal.add_argument("--out", default="calibration/calibration.json",
                        help="Output calibration file")
    ap_cal.set_defaults(func=do_calibrate)

    # detect
    ap_det = sub.add_parser("detect", help="Detect objects and map to robot XY")
    ap_det.add_argument("--image", default="data/images/calib_image.jpeg",
                        help="Path to scene image")
    ap_det.add_argument("--calib", default="calibration/calibration.json",
                        help="Calibration file containing homography H")
    ap_det.add_argument("--color", default=None,
                        help="Filter by color: red/yellow/orange/green/blue/purple or 'any'")
    ap_det.add_argument("--shape", default=None,
                        help="Optional shape filter: square/circle/other")
    ap_det.add_argument("--mode", choices=["plan", "execute"], default="plan",
                        help="Plan = no motion; Execute = run pick-and-place")
    ap_det.add_argument("--camera", type=int, default=None,
                        help="USB camera index (e.g., 0). If set, capture one frame instead of --image.")
    ap_det.set_defaults(func=do_detect)

    # pick alias (execute)
    ap_pick = sub.add_parser("pick", help="Detect and execute pick-and-place (alias)")
    ap_pick.add_argument("--image", default="data/images/calib_image.jpeg")
    ap_pick.add_argument("--calib", default="calibration/calibration.json")
    ap_pick.add_argument("--color", default=None)
    ap_pick.add_argument("--shape", default=None)
    ap_pick.add_argument("--camera", type=int, default=None)
    def _alias_pick(args):
        args.mode = "execute"
        return do_detect(args)
    ap_pick.set_defaults(func=_alias_pick)

    return ap

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()