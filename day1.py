import sys
import urllib.request
import os
import glob

from pose_utils import (
    compare_angles,
    detect_pose_in_image,
    draw_pose_landmarks,
    get_pose_angles,
)
from camera_utils import find_available_camera, list_all_cameras

# Load the reference image for easy mode
reference_image_path = "easy-1.jfif"
if not os.path.exists(reference_image_path):
    print(f"Error: Reference image {reference_image_path} not found!")
    sys.exit(1)

pose_images = sorted(glob.glob("easy-1.jpg"))
if not pose_images:
    print("Error: No pose images found! Looking for easy-1.jpg")
    sys.exit(1)
current_pose = 0
print(f"Found {len(pose_images)} pose images: {pose_images}")

try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError as e:
    print("Missing dependency:", e)
    print("Install required packages with: python -m pip install opencv-python mediapipe")
    sys.exit(1)

# Download the pose landmarker model if it doesn't exist
model_path = 'pose_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading pose detection model...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded successfully!")

# Initialize the pose landmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO)  # Use VIDEO mode for video streaming
detector = vision.PoseLandmarker.create_from_options(options)

# For VIDEO mode, we need to track timestamps
import time
start_time = time.time()
last_debug_time = 0
    """Find the first available camera"""
    for i in range(5):  # Check cameras 0, 1, 2, 3, 4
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
    """List all available cameras with names"""
    cameras = []
    for i in range(10):  # Check up to 10 cameras
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                # Try to get camera name (works on some systems)
                camera_name = f"Camera {i}"
                try:
                    # This might work on some Windows systems
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                except:
                    pass
                cameras.append((i, camera_name, frame.shape))
            cap.release()
    return cameras



print("\nScanning for available cameras...")
available_cameras = list_all_cameras()

if not available_cameras:
    print("❌ No cameras found!")
    print("Make sure Camo Studio is running and connected to your iPhone")
    sys.exit(1)

print(f"\nFound {len(available_cameras)} camera(s):")
for i, (idx, name, shape) in enumerate(available_cameras):
    resolution = f"{shape[1]}x{shape[0]}"
    print(f"  {i+1}. Camera {idx} - {resolution}")

print("\n💡 Look for the Camo camera (usually higher index, different resolution)")
print("   Camo cameras often appear as 'Camo' or have unique resolutions")

if len(available_cameras) == 1:
    selected_idx = 0
    print("✓ Only one camera found, using it automatically")
else:
    while True:
        try:
            choice_num = input(f"\nSelect camera number (1-{len(available_cameras)}) for Camo: ").strip()
            selected_idx = int(choice_num) - 1
            if 0 <= selected_idx < len(available_cameras):
                break
            else:
                print("Invalid choice. Please enter a valid number.")
        except ValueError:
            print("Please enter a number.")

camera_index = available_cameras[selected_idx][0]
cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
print(f"✓ Using camera {camera_index} (Camo Studio virtual camera)")

# Verify camera is working
if not cap.isOpened():
    print(f"Error: Cannot open camera {camera_index}")
    sys.exit(1)

ret, test_frame = cap.read()
if not ret or test_frame is None:
    print("Error: Cannot read from camera")
    cap.release()
    sys.exit(1)

print("Camera initialized successfully!")
if not cap.isOpened():
    print("ERROR: Camera not accessible")
    exit()

# Load reference image and detect its pose
reference_image = cv2.imread(reference_image_path)
ref_landmark_list, reference_angles = detect_pose_in_image(reference_image, detector, start_time)

if reference_angles:
    print("\n✓ Reference image analyzed successfully!")
    print("Reference pose angles:")
    for joint, angle in reference_angles.items():
        print(f"  {joint}: {angle:.1f}°")
else:
    print("Warning: Could not detect pose in reference image")

while True:
    # Check if we've gone through all poses
    if current_pose >= len(pose_images):
        # Show congratulations message on the frame
        cv2.putText(frame, "CONGRATULATIONS!", (200, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
        cv2.putText(frame, "You completed all poses!", (200, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(frame, "Tap SPACE to exit", (250, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow("Pose Detection", frame)

        # Wait for space key to exit
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == 32:  # Space key
                cap.release()
                cv2.destroyAllWindows()
                sys.exit(0)
            elif key == 27:  # ESC key also exits
                cap.release()
                cv2.destroyAllWindows()
                sys.exit(0)

    success, frame = cap.read()
    if not success or frame is None:
        print("Warning: Could not read frame from camera, retrying...")
        cv2.waitKey(100)  # Wait a bit before trying again
        continue

    # Detect pose BEFORE overlaying reference image
    # Convert to MediaPipe Image format (clean camera frame only)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    # Detect pose landmarks (VIDEO mode requires timestamp)
    timestamp_ms = int((time.time() - start_time) * 1000)
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    # NOW display reference image in SEPARATE window (not as overlay)
    ref = cv2.imread(pose_images[current_pose])
    if ref is not None:
        ref = cv2.resize(ref, (400, 400))
        cv2.putText(ref, f"Pose {current_pose + 1}/{len(pose_images)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(ref, "REFERENCE - COPY THIS", (50, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Reference Pose", ref)

    # Display instructions
    cv2.putText(frame, "COPY THE POSE", (400, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # Draw landmarks if detected
    pose_matched = False
    if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
        landmark_list = detection_result.pose_landmarks[0]
        camera_angles = get_pose_angles(landmark_list)
        draw_pose_landmarks(frame, landmark_list)

        if reference_angles:
            match_percentage, angle_matches = compare_angles(reference_angles, camera_angles, threshold=20)
            y_offset = 100
            cv2.putText(frame, f"Pose Match: {match_percentage:.0f}%", (50, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            y_offset += 40
            cv2.putText(frame, "Angle Comparison:", (50, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
            y_offset += 30

            for joint, data in angle_matches.items():
                color = (0, 255, 0) if data['match'] else (0, 0, 255)
                text = f"{joint}: {data['camera']:.0f}° (ref: {data['reference']:.0f}°)"
                cv2.putText(frame, text, (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                y_offset += 25

            if match_percentage > 70:
                cv2.putText(frame, "EXCELLENT POSE MATCH!", (200, frame.shape[0] - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
                pose_matched = True
        else:
            cv2.putText(frame, "Reference pose not available", (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "Pose not detected", (400, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Display the frame
    cv2.imshow("Pose Detection", frame)

    # If pose matched, advance to next image
    if pose_matched:
        print(f"✓ Pose {current_pose + 1} matched! Moving to next...")
        cv2.waitKey(1500)  # Show success for 1.5 seconds
        current_pose += 1

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()