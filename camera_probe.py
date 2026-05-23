import argparse
import time

import cv2


BACKENDS = [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("AUTO", cv2.CAP_ANY),
]


def probe(index, backend_name, backend):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return {
            "index": index,
            "backend": backend_name,
            "opened": False,
            "read": False,
        }

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    time.sleep(0.25)

    ok = False
    frame = None
    for _ in range(8):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            break
        time.sleep(0.08)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()

    result = {
        "index": index,
        "backend": backend_name,
        "opened": True,
        "read": bool(ok),
        "width": width,
        "height": height,
        "fps": round(float(fps), 2),
    }

    if ok and frame is not None:
        path = f"camera_probe_index{index}_{backend_name}.jpg"
        cv2.imwrite(path, frame)
        result["sample"] = path

    return result


def main():
    parser = argparse.ArgumentParser(description="Probe local camera indexes with OpenCV.")
    parser.add_argument("--max-index", type=int, default=6)
    args = parser.parse_args()

    print("Camera probe start")
    print("Try indexes: 0..{}".format(args.max_index - 1))
    print()

    found = []
    for index in range(args.max_index):
        for backend_name, backend in BACKENDS:
            result = probe(index, backend_name, backend)
            status = "OK" if result["read"] else "NO"
            detail = ""
            if result["opened"]:
                detail = " opened, {}x{}, fps {}".format(
                    result.get("width", 0),
                    result.get("height", 0),
                    result.get("fps", 0),
                )
            print("index {} / {:5s}: {}{}".format(index, backend_name, status, detail))
            if result["read"]:
                print("  sample saved:", result["sample"])
                found.append(result)
                break

    print()
    if found:
        best = found[0]
        print("Recommended camera index:", best["index"])
        print("Recommended backend:", best["backend"])
    else:
        print("No readable camera found. Check privacy permission or close apps using the camera.")


if __name__ == "__main__":
    main()
