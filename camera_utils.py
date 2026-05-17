import cv2


def find_available_camera():
    """Find the first available camera on the system."""
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"Camera {i}: Available ({frame.shape[1]}x{frame.shape[0]})")
                cap.release()
                return i
        cap.release()
    return None


def list_all_cameras():
    """List all available cameras with index and frame shape."""
    cameras = []
    for i in range(10):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                camera_name = f"Camera {i}"
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                except Exception:
                    pass
                cameras.append((i, camera_name, frame.shape))
            cap.release()
    return cameras
