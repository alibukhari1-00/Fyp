import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import csv
import os
from userprofile import UserProfile, get_skin_tone_name, get_person_skin_tone

# --- Global Flags and Configuration ---
KNOWN_HEIGHT_CM = None
SMOOTHING_FRAMES = 10  # Last 10 frames for smoothing
CSV_FILENAME = 'measurements.csv'
SAVE_FLAG = False
CURRENT_USER = UserProfile()

# --- MediaPipe Setup ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    model_complexity=2
)
mp_drawing = mp.solutions.drawing_utils

# --- Smoothing Buffers ---
shoulder_buffer = deque(maxlen=SMOOTHING_FRAMES)
torso_buffer = deque(maxlen=SMOOTHING_FRAMES)
chest_buffer = deque(maxlen=SMOOTHING_FRAMES)
waist_buffer = deque(maxlen=SMOOTHING_FRAMES)
arm_buffer = deque(maxlen=SMOOTHING_FRAMES)
leg_buffer = deque(maxlen=SMOOTHING_FRAMES)
collar_buffer = deque(maxlen=SMOOTHING_FRAMES)

FINAL_MEASUREMENTS = {}

# --- Helper Functions ---
def get_user_height():
    global KNOWN_HEIGHT_CM
    CURRENT_USER.input_initial_data()
    while True:
        try:
            height = float(input("\n[SETUP] Enter your real height in CM (e.g., 175): "))
            if 50 < height < 300:
                KNOWN_HEIGHT_CM = height
                print(f"[SETUP] Height set: {KNOWN_HEIGHT_CM} cm. Starting measurement...")
                break
            else:
                print("Invalid height. Enter a realistic value in CM.")
        except ValueError:
            print("Invalid input. Numbers only.")

def calculate_distance(p1, p2, width, height):
    x_dist = (p1.x - p2.x) * width
    y_dist = (p1.y - p2.y) * height
    z_dist = (p1.z - p2.z) * width
    return np.sqrt(x_dist**2 + y_dist**2 + z_dist**2)

def pixel_to_cm(pixel_measurement, person_pixel_height):
    if person_pixel_height > 0 and KNOWN_HEIGHT_CM:
        return pixel_measurement * (KNOWN_HEIGHT_CM / person_pixel_height)
    return 0

def estimate_circumference(frontal_width_cm, type='waist'):
    if type == 'waist': m, c = 2.0, 15.0
    elif type == 'chest': m, c = 2.0, 20.0
    elif type == 'collar': m, c = 2.5, 15.0
    else: return frontal_width_cm
    return (m * frontal_width_cm) + c

def is_visible(*landmarks, min_visibility=0.5):
    return all(lm.visibility >= min_visibility for lm in landmarks)

def save_to_csv(measurements, detected_skin_tone):
    global CSV_FILENAME
    measurement_id = f"{time.time():.0f}"
    file_exists = os.path.isfile(CSV_FILENAME)

    try:
        with open(CSV_FILENAME, 'a', newline='') as file:
            fieldnames = ['Timestamp', 'Profile_Name', 'Measurement_ID'] + list(measurements.keys())
            writer = csv.DictWriter(file, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()

            row = {
                'Timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                'Profile_Name': CURRENT_USER.name,
                'Measurement_ID': measurement_id,
            }
            for k, v in measurements.items():
                row[k] = f"{v:.2f}" if v > 0 else 'N/A'

            writer.writerow(row)

        print(f"[SUCCESS] Measurements saved: '{CSV_FILENAME}' (ID: {measurement_id})")
        CURRENT_USER.set_detected_data(detected_skin_tone, measurements, measurement_id)
        CURRENT_USER.save_profile_to_csv()

    except Exception as e:
        print(f"[ERROR] Failed to save CSV: {e}")

# --- Main Application Loop ---
def run_measurement_app():
    global FINAL_MEASUREMENTS, SAVE_FLAG

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Camera could not be opened.")
        return

    get_user_height()

    print(f"[INFO] Camera active. Measuring for {CURRENT_USER.name}...")

    # Countdown display
    start_time = time.time()
    while time.time() - start_time < 5:
        ret, frame = cap.read()
        if not ret: continue
        cv2.putText(frame, f"STARTING IN {5 - int(time.time() - start_time)} SECONDS...", (100, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        cv2.putText(frame, "Stand straight! Press 'S' to save, 'Q' to exit.", (100, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow('AI Body Measurement', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            cap.release()
            cv2.destroyAllWindows()
            return

    # Main loop
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: continue

        h, w, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        # Initialize measurements
        shoulder_cm_raw = torso_cm_raw = chest_circ_cm = waist_circ_cm = arm_cm_raw = leg_cm_raw = collar_circ_cm = 0
        person_pixel_height = 0
        detected_skin_tone = "Detecting..."

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            detected_skin_tone = get_person_skin_tone(frame, results.pose_landmarks, w, h)

            # Landmarks
            L_SHOULDER = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            R_SHOULDER = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
            L_ANKLE = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE]
            R_ANKLE = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE]
            NOSE = landmarks[mp_pose.PoseLandmark.NOSE]
            L_HIP = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
            R_HIP = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
            L_ELBOW = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW]
            L_WRIST = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]

            # Pixel height
            if is_visible(NOSE, L_ANKLE, R_ANKLE):
                mid_ankle_y = (L_ANKLE.y + R_ANKLE.y) / 2
                person_pixel_height = (mid_ankle_y - NOSE.y) * h

            # Raw measurements
            if person_pixel_height > 0:
                if is_visible(L_SHOULDER, R_SHOULDER):
                    shoulder_cm_raw = pixel_to_cm(calculate_distance(L_SHOULDER, R_SHOULDER, w, h), person_pixel_height)
                if is_visible(L_SHOULDER, L_HIP):
                    torso_cm_raw = pixel_to_cm(calculate_distance(L_SHOULDER, L_HIP, w, h), person_pixel_height)
                if shoulder_cm_raw > 0:
                    chest_circ_cm = estimate_circumference(pixel_to_cm(calculate_distance(L_SHOULDER, R_SHOULDER, w, h) * 0.95, person_pixel_height), 'chest')
                    collar_circ_cm = estimate_circumference(pixel_to_cm(calculate_distance(L_SHOULDER, R_SHOULDER, w, h) * 0.25, person_pixel_height), 'collar')
                if is_visible(L_HIP, R_HIP):
                    waist_circ_cm = estimate_circumference(pixel_to_cm(calculate_distance(L_HIP, R_HIP, w, h) * 0.9, person_pixel_height), 'waist')
                if is_visible(L_SHOULDER, L_ELBOW, L_WRIST):
                    arm_cm_raw = pixel_to_cm(calculate_distance(L_SHOULDER, L_ELBOW, w, h) + calculate_distance(L_ELBOW, L_WRIST, w, h), person_pixel_height)
                if is_visible(L_HIP, L_ANKLE):
                    leg_cm_raw = pixel_to_cm(calculate_distance(L_HIP, L_ANKLE, w, h), person_pixel_height)

            # Smoothing
            if shoulder_cm_raw > 0: shoulder_buffer.append(shoulder_cm_raw)
            if torso_cm_raw > 0: torso_buffer.append(torso_cm_raw)
            if chest_circ_cm > 0: chest_buffer.append(chest_circ_cm)
            if waist_circ_cm > 0: waist_buffer.append(waist_circ_cm)
            if arm_cm_raw > 0: arm_buffer.append(arm_cm_raw)
            if leg_cm_raw > 0: leg_buffer.append(leg_cm_raw)
            if collar_circ_cm > 0: collar_buffer.append(collar_circ_cm)

            # Smoothed measurements
            FINAL_MEASUREMENTS = {
                'Shoulder Width': np.mean(shoulder_buffer) if shoulder_buffer else 0,
                'Chest Circumference': np.mean(chest_buffer) if chest_buffer else 0,
                'Waist Circumference': np.mean(waist_buffer) if waist_buffer else 0,
                'Torso Height': np.mean(torso_buffer) if torso_buffer else 0,
                'Arm Length (L)': np.mean(arm_buffer) if arm_buffer else 0,
                'Leg Length (L-Hip to Ankle)': np.mean(leg_buffer) if leg_buffer else 0,
                'Collar Circumference': np.mean(collar_buffer) if collar_buffer else 0,
            }

            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Display
            y_offset = 30
            cv2.putText(frame, f"User: {CURRENT_USER.name} (Age: {CURRENT_USER.age})", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 30
            cv2.putText(frame, f"Skin Tone: {detected_skin_tone}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 30
            cv2.line(frame, (10, y_offset), (300, y_offset), (255, 255, 255), 1)
            y_offset += 30
            for k, v in FINAL_MEASUREMENTS.items():
                color = (0, 255, 0) if v > 0 else (0, 0, 255)
                display_val = f"{v:.2f} cm" if v > 0 else "N/A"
                cv2.putText(frame, f"{k}: {display_val}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                y_offset += 30

            cv2.putText(frame, "Press 'S' to save, 'Q' to exit.", (10, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"CALIBRATED HEIGHT: {KNOWN_HEIGHT_CM} CM", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow('AI Body Measurement', frame)

        key = cv2.waitKey(5) & 0xFF
        if key == ord('s'):
            if FINAL_MEASUREMENTS and any(v > 0 for v in FINAL_MEASUREMENTS.values()):
                print("[MAIN LOOP] Saving measurements...")
                save_to_csv(FINAL_MEASUREMENTS, detected_skin_tone)
            else:
                print("[INFO] No valid measurements to save.")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_measurement_app()
