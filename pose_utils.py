import time
import numpy as np

LANDMARKS = {
    'NOSE': 0,
    'LEFT_EYE': 2,
    'RIGHT_EYE': 5,
    'LEFT_EAR': 7,
    'RIGHT_EAR': 8,
    'LEFT_SHOULDER': 11,
    'RIGHT_SHOULDER': 12,
    'LEFT_ELBOW': 13,
    'RIGHT_ELBOW': 14,
    'LEFT_WRIST': 15,
    'RIGHT_WRIST': 16,
    'LEFT_HIP': 23,
    'RIGHT_HIP': 24,
    'LEFT_KNEE': 25,
    'RIGHT_KNEE': 26,
    'LEFT_ANKLE': 27,
    'RIGHT_ANKLE': 28
}


def calculate_angle(point_a, point_b, point_c):
    """Return the angle in degrees between three pose landmarks."""
    a = np.array([point_a.x, point_a.y])
    b = np.array([point_b.x, point_b.y])
    c = np.array([point_c.x, point_c.y])

    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def get_pose_angles(landmark_list):
    """Extract the primary pose angles from MediaPipe landmarks."""
    angles = {}

    if len(landmark_list) < 29:
        return angles

    try:
        angles['left_elbow'] = calculate_angle(
            landmark_list[LANDMARKS['LEFT_SHOULDER']],
            landmark_list[LANDMARKS['LEFT_ELBOW']],
            landmark_list[LANDMARKS['LEFT_WRIST']]
        )
    except Exception:
        pass

    try:
        angles['right_elbow'] = calculate_angle(
            landmark_list[LANDMARKS['RIGHT_SHOULDER']],
            landmark_list[LANDMARKS['RIGHT_ELBOW']],
            landmark_list[LANDMARKS['RIGHT_WRIST']]
        )
    except Exception:
        pass

    try:
        angles['left_knee'] = calculate_angle(
            landmark_list[LANDMARKS['LEFT_HIP']],
            landmark_list[LANDMARKS['LEFT_KNEE']],
            landmark_list[LANDMARKS['LEFT_ANKLE']]
        )
    except Exception:
        pass

    try:
        angles['right_knee'] = calculate_angle(
            landmark_list[LANDMARKS['RIGHT_HIP']],
            landmark_list[LANDMARKS['RIGHT_KNEE']],
            landmark_list[LANDMARKS['RIGHT_ANKLE']]
        )
    except Exception:
        pass

    try:
        angles['left_hip'] = calculate_angle(
            landmark_list[LANDMARKS['LEFT_SHOULDER']],
            landmark_list[LANDMARKS['LEFT_HIP']],
            landmark_list[LANDMARKS['LEFT_KNEE']]
        )
    except Exception:
        pass

    try:
        angles['right_hip'] = calculate_angle(
            landmark_list[LANDMARKS['RIGHT_SHOULDER']],
            landmark_list[LANDMARKS['RIGHT_HIP']],
            landmark_list[LANDMARKS['RIGHT_KNEE']]
        )
    except Exception:
        pass

    # Head angles
    try:
        angles['head_tilt'] = calculate_angle(
            landmark_list[LANDMARKS['LEFT_EAR']],
            landmark_list[LANDMARKS['NOSE']],
            landmark_list[LANDMARKS['RIGHT_EAR']]
        )
    except Exception:
        pass

    try:
        angles['head_turn'] = calculate_angle(
            landmark_list[LANDMARKS['LEFT_EYE']],
            landmark_list[LANDMARKS['NOSE']],
            landmark_list[LANDMARKS['RIGHT_EYE']]
        )
    except Exception:
        pass

    return angles


def compare_angles(reference_angles, camera_angles, threshold=15):
    """Compare reference angles with camera angles and return a match score."""
    if not reference_angles or not camera_angles:
        return 0, {}

    matches = {}
    total = 0
    matched = 0

    for key, ref_angle in reference_angles.items():
        cam_angle = camera_angles.get(key)
        if cam_angle is None:
            continue

        total += 1
        diff = abs(ref_angle - cam_angle)
        is_match = diff <= threshold
        if is_match:
            matched += 1

        matches[key] = {
            'reference': ref_angle,
            'camera': cam_angle,
            'diff': diff,
            'match': is_match
        }

    percentage = (matched / total * 100) if total > 0 else 0
    return percentage, matches


def detect_pose_in_image(image, detector, start_time):
    """Detect pose landmarks in an image and return the landmark list and angles."""
    import mediapipe as mp

    if image is None:
        return None, {}

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    timestamp_ms = int((time.time() - start_time) * 1000)
    detection_result = detector.detect_for_video(mp_image, timestamp_ms)

    if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
        landmark_list = detection_result.pose_landmarks[0]
        angles = get_pose_angles(landmark_list)
        return landmark_list, angles

    return None, {}


def draw_pose_landmarks(frame, landmark_list):
    """Draw the main pose joints and limb segments on the frame."""
    import cv2
    
    def to_pixels(landmark):
        return (int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0]))

    def draw_joint(landmark, color, size=8):
        cv2.circle(frame, to_pixels(landmark), size, color, -1)

    def draw_line(landmark_a, landmark_b, color, thickness=2):
        cv2.line(frame, to_pixels(landmark_a), to_pixels(landmark_b), color, thickness)

    # Head landmarks
    nose = landmark_list[LANDMARKS['NOSE']]
    left_eye = landmark_list[LANDMARKS['LEFT_EYE']]
    right_eye = landmark_list[LANDMARKS['RIGHT_EYE']]
    left_ear = landmark_list[LANDMARKS['LEFT_EAR']]
    right_ear = landmark_list[LANDMARKS['RIGHT_EAR']]

    # Body landmarks
    left_shoulder = landmark_list[LANDMARKS['LEFT_SHOULDER']]
    right_shoulder = landmark_list[LANDMARKS['RIGHT_SHOULDER']]
    left_elbow = landmark_list[LANDMARKS['LEFT_ELBOW']]
    right_elbow = landmark_list[LANDMARKS['RIGHT_ELBOW']]
    left_wrist = landmark_list[LANDMARKS['LEFT_WRIST']]
    right_wrist = landmark_list[LANDMARKS['RIGHT_WRIST']]
    left_hip = landmark_list[LANDMARKS['LEFT_HIP']]
    right_hip = landmark_list[LANDMARKS['RIGHT_HIP']]
    left_knee = landmark_list[LANDMARKS['LEFT_KNEE']]
    right_knee = landmark_list[LANDMARKS['RIGHT_KNEE']]
    left_ankle = landmark_list[LANDMARKS['LEFT_ANKLE']]
    right_ankle = landmark_list[LANDMARKS['RIGHT_ANKLE']]

    # Draw head
    draw_joint(nose, (0, 165, 255), 8)  # Orange
    draw_joint(left_eye, (255, 0, 0), 6)  # Blue
    draw_joint(right_eye, (255, 0, 0), 6)  # Blue
    draw_joint(left_ear, (255, 128, 0), 7)  # Cyan
    draw_joint(right_ear, (255, 128, 0), 7)  # Cyan
    draw_line(left_eye, nose, (100, 200, 200), 2)
    draw_line(right_eye, nose, (100, 200, 200), 2)
    draw_line(left_ear, left_eye, (100, 100, 255), 2)
    draw_line(right_ear, right_eye, (100, 100, 255), 2)

    # Draw arms
    draw_line(left_shoulder, left_elbow, (200, 100, 0), 3)
    draw_line(left_elbow, left_wrist, (200, 100, 0), 3)
    draw_joint(left_shoulder, (255, 0, 0), 8)
    draw_joint(left_elbow, (200, 100, 0), 7)
    draw_joint(left_wrist, (0, 255, 255), 10)

    draw_line(right_shoulder, right_elbow, (100, 200, 0), 3)
    draw_line(right_elbow, right_wrist, (100, 200, 0), 3)
    draw_joint(right_shoulder, (255, 0, 0), 8)
    draw_joint(right_elbow, (100, 200, 0), 7)
    draw_joint(right_wrist, (255, 255, 0), 10)

    # Draw legs
    draw_line(left_hip, left_knee, (100, 100, 200), 3)
    draw_line(left_knee, left_ankle, (100, 100, 200), 3)
    draw_joint(left_hip, (0, 100, 255), 8)
    draw_joint(left_knee, (100, 100, 200), 7)
    draw_joint(left_ankle, (0, 255, 0), 10)

    draw_line(right_hip, right_knee, (100, 50, 200), 3)
    draw_line(right_knee, right_ankle, (100, 50, 200), 3)
    draw_joint(right_hip, (0, 100, 255), 8)
    draw_joint(right_knee, (100, 50, 200), 7)
    draw_joint(right_ankle, (0, 255, 0), 10)

    # Draw torso
    draw_line(left_shoulder, right_shoulder, (150, 150, 0), 3)
    draw_line(left_shoulder, left_hip, (150, 100, 100), 3)
    draw_line(right_shoulder, right_hip, (150, 100, 100), 3)
    draw_line(left_hip, right_hip, (150, 150, 0), 3)
    draw_line(nose, left_shoulder, (100, 150, 150), 2)
    draw_line(nose, right_shoulder, (100, 150, 150), 2)
