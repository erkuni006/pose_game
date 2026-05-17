import sys
import urllib.request
import os
import glob
import time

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

# Import pose utilities
from pose_utils import detect_pose_in_image, get_pose_angles, draw_pose_landmarks, compare_angles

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
start_time = time.time()
last_debug_time = 0

# Create snapshots folder if it doesn't exist
snapshots_folder = "snapshots"
if not os.path.exists(snapshots_folder):
    os.makedirs(snapshots_folder)
    print(f"✓ Created '{snapshots_folder}' folder for storing snapshots")

# Try different camera indices
def find_available_camera():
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

while True:
    # Check if we've gone through all poses
    if current_pose >= len(pose_images):
        # Show congratulations message on the frame
        ret, frame = cap.read()
        if ret and frame is not None:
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
        cv2.waitKey(100)
        continue

    # Get current time for timer
    elapsed_time = time.time() - start_time
    
    # Detect pose
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    timestamp_ms = int(elapsed_time * 1000)
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    # Display reference image in SEPARATE window
    ref = cv2.imread(pose_images[current_pose])
    if ref is not None:
        ref = cv2.resize(ref, (400, 400))
        cv2.putText(ref, f"Pose {current_pose + 1}/{len(pose_images)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(ref, "REFERENCE - COPY THIS", (50, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Reference Pose", ref)

    # Display instructions
    cv2.putText(frame, "COPY THE POSE (15 SEC TIMER)", (250, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # Draw landmarks if detected
    if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
        landmark_list = detection_result.pose_landmarks[0]
        
        # Draw full pose skeleton with head
        draw_pose_landmarks(frame, landmark_list)
        
        # Get current pose angles
        camera_angles = get_pose_angles(landmark_list)
        
        # Display some key angles on screen
        cv2.putText(frame, f"Head Tilt: {camera_angles.get('head_tilt', 0):.1f}°", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(frame, f"Head Turn: {camera_angles.get('head_turn', 0):.1f}°", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    else:
        cv2.putText(frame, "Pose not detected", (250, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Timer countdown (15 seconds)
    timer_value = max(0, 15 - int(elapsed_time % 15))
    timer_color = (0, 255, 0) if timer_value > 5 else (0, 165, 255) if timer_value > 2 else (0, 0, 255)
    cv2.putText(frame, f"Time: {timer_value}s", (frame.shape[1] - 200, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, timer_color, 3)

    # Display the frame
    cv2.imshow("Pose Detection", frame)

    # Check if 15 seconds have elapsed
    if timer_value == 0 and elapsed_time >= 15:
        print(f"\n⏱️ Timer reached 0! Taking snapshot for comparison...")
        
        # Take snapshot of current frame
        snapshot = frame.copy()
        
        # Save snapshot to folder
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_filename = f"{snapshots_folder}/pose{current_pose + 1}_{timestamp}.jpg"
        cv2.imwrite(snapshot_filename, snapshot)
        print(f"💾 Snapshot saved: {snapshot_filename}")
        
        # Detect pose in snapshot
        mp_snapshot = mp.Image(image_format=mp.ImageFormat.SRGB, data=snapshot)
        snapshot_timestamp_ms = int(elapsed_time * 1000)
        snapshot_detection = detector.detect_for_video(mp_snapshot, snapshot_timestamp_ms)
        
        # Get reference angles
        ref_image = cv2.imread(pose_images[current_pose])
        if ref_image is not None and snapshot_detection.pose_landmarks and len(snapshot_detection.pose_landmarks) > 0:
            ref_image_rgb = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)
            mp_ref = mp.Image(image_format=mp.ImageFormat.SRGB, data=ref_image_rgb)
            ref_timestamp_ms = 0
            ref_detection = detector.detect_for_video(mp_ref, ref_timestamp_ms)
            
            if ref_detection.pose_landmarks and len(ref_detection.pose_landmarks) > 0:
                ref_angles = get_pose_angles(ref_detection.pose_landmarks[0])
                snapshot_angles = get_pose_angles(snapshot_detection.pose_landmarks[0])
                
                # Compare angles
                match_percentage, matches = compare_angles(ref_angles, snapshot_angles, threshold=20)
                
                print(f"\n📊 Pose Comparison Results:")
                print(f"   Match Score: {match_percentage:.1f}%")
                for angle_name, details in matches.items():
                    print(f"   {angle_name}: {details['reference']:.1f}° vs {details['camera']:.1f}° (diff: {details['diff']:.1f}°) {'✓' if details['match'] else '✗'}")
                
                # Show result on screen
                result_frame = snapshot.copy()
                if match_percentage >= 70:
                    cv2.putText(result_frame, f"GREAT! {match_percentage:.0f}% Match", (200, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                    cv2.putText(result_frame, "Press SPACE to continue", (200, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    advance_pose = True
                elif match_percentage >= 50:
                    cv2.putText(result_frame, f"CLOSE! {match_percentage:.0f}% Match", (200, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)
                    cv2.putText(result_frame, "Press SPACE to try again", (200, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    advance_pose = False
                else:
                    cv2.putText(result_frame, f"Try again! {match_percentage:.0f}% Match", (150, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                    cv2.putText(result_frame, "Press SPACE to retry", (200, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    advance_pose = False
                
                cv2.imshow("Pose Detection", result_frame)
                
                # Wait for spacebar
                while True:
                    key = cv2.waitKey(100) & 0xFF
                    if key == 32:  # Space key
                        if advance_pose and match_percentage >= 70:
                            print(f"✓ Pose {current_pose + 1} matched! Moving to next...")
                            current_pose += 1
                            start_time = time.time()  # Reset timer
                        elif match_percentage < 70:
                            start_time = time.time()  # Reset timer for retry
                        break
                    elif key == 27:  # ESC to exit
                        cap.release()
                        cv2.destroyAllWindows()
                        sys.exit(0)
            else:
                print("Could not detect reference pose")
                start_time = time.time()  # Reset timer
        else:
            print("Could not detect snapshot pose or load reference")
            start_time = time.time()  # Reset timer

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()