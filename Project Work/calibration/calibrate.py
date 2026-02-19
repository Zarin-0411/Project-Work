import cv2
import numpy as np
from pathlib import Path
from perception.geometry import compute_homography
from calibration.io import save_calibration

CLICK_COLOR = (0, 255, 0)

def run_calibration(image_path: str, out_path: str = "calibration/calibration.json"):
    img = cv2.imread(image_path)
    clone = img.copy()
    h, w = img.shape[:2]
    print(f"[INFO] Loaded image {image_path} ({w}x{h})")

    img_pts = []
    robot_pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            cv2.circle(img, (x,y), 5, CLICK_COLOR, -1)
            img_pts.append((x,y))
            print(f"Clicked image point (u,v)=({x},{y}). Now type robot X Y in mm, e.g., 150 200:")
            cv2.imshow("calibration", img)

    cv2.namedWindow("calibration")
    cv2.imshow("calibration", img)
    cv2.setMouseCallback("calibration", on_mouse)

    print("[INSTR] Click at least 4 grid intersections in the image window.")
    print("[INSTR] After EACH click, come back to console and type: X Y (mm).")
    print("[INSTR] Press 'q' in the image window when done.")

    while True:
        key = cv2.waitKey(1) & 0xFF
        # When user clicks, we expect console input
        if len(robot_pts) < len(img_pts):
            try:
                txt = input("Enter robot X Y (mm): ").strip()
                X, Y = map(float, txt.split())
                robot_pts.append((X, Y))
            except Exception as e:
                print("Invalid input, try again, e.g., 120 200")
                img_pts.pop()  # rollback the last image point if input failed
        if key == ord('q'):
            break

    cv2.destroyAllWindows()

    if len(img_pts) < 4:
        print("[ERROR] Need >= 4 correspondences.")
        return

    H = compute_homography(img_pts, robot_pts)
    meta = {
        "image_path": image_path,
        "image_size": (w,h),
        "num_points": len(img_pts)
    }
    save_calibration(Path(out_path), H, meta)
    print(f"[OK] Saved calibration to {out_path}")
