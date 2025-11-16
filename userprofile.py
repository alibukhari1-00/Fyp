import csv
import os
import time
import numpy as np
import cv2
import mediapipe as mp

# --- User Profile Class ---

class UserProfile:
    """Handles user data input and storage."""
    
    PROFILE_FILENAME = 'final_user_profiles.csv'

    def __init__(self):
        self.name = None
        self.age = None
        self.skin_tone = "N/A"
        self.size_summary = "N/A"
        # Unique ID is generated in the main loop and passed here on save
        self.last_measurement_id = f"{time.time():.0f}" 

    def input_initial_data(self):
        """Asks the user for name and age."""
        print("\n--- User Profile Setup ---")
        while True:
            name = input("Enter your Name: ").strip()
            if name:
                self.name = name
                break
            print("Name cannot be empty.")

        while True:
            try:
                age = int(input("Enter your Age: ").strip())
                if 5 <= age <= 100:
                    self.age = age
                    break
                print("Please enter a realistic age.")
            except ValueError:
                print("Invalid input. Please enter a number for age.")
        
        print(f"\n[PROFILE] Profile created for {self.name} (Age: {self.age}).")

    def set_detected_data(self, skin_tone, measurements, measurement_id):
        """Sets the detected dominant skin tone, generates a size summary, and updates ID."""
        self.skin_tone = skin_tone
        self.last_measurement_id = measurement_id
        self._generate_size_summary(measurements)

    def _generate_size_summary(self, measurements):
        """Generates a simple size summary including all primary measurements."""
        if not measurements or not any(v > 0 for v in measurements.values()):
            self.size_summary = "No valid measurements recorded."
            return
            
        summary_parts = []
        
        # Format the most relevant measurements for the summary string
        chest = measurements.get('Chest Circumference', 0)
        waist = measurements.get('Waist Circumference', 0)
        shoulder = measurements.get('Shoulder Width', 0)

        # Basic size classification based on Chest/Shoulder (proxies)
        if chest > 110 or shoulder > 48:
            size = "L/XL"
        elif chest > 90 or shoulder > 42:
            size = "M"
        else:
            size = "S"
            
        summary_parts.append(f"Size: {size}")
        summary_parts.append(f"C: {chest:.1f} cm")
        summary_parts.append(f"W: {waist:.1f} cm")
        summary_parts.append(f"Sh: {shoulder:.1f} cm")
        
        self.size_summary = ", ".join(summary_parts)


    def save_profile_to_csv(self):
        """Saves or updates the user profile to a SEPARATE CSV."""
        file_exists = os.path.isfile(self.PROFILE_FILENAME)
        
        data = {
            'Timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'Name': self.name,
            'Age': self.age,
            'Last_Measurement_ID': self.last_measurement_id, 
            'Detected_Skin_Tone': self.skin_tone,
            'Size_Summary': self.size_summary 
        }

        try:
            with open(self.PROFILE_FILENAME, mode='a', newline='') as file:
                fieldnames = list(data.keys())
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                
                if not file_exists:
                    writer.writeheader()
                
                writer.writerow(data)
                
            print(f"\n[SUCCESS] Profile saved to '{self.PROFILE_FILENAME}'")
            
        except Exception as e:
            print(f"\n[ERROR] Failed to save profile CSV: {e}")

# --- SKIN TONE DETECTION HELPER FUNCTIONS ---

FACE_SAMPLE_POINTS = [
    mp.solutions.pose.PoseLandmark.NOSE,
    mp.solutions.pose.PoseLandmark.LEFT_EYE_INNER,
    mp.solutions.pose.PoseLandmark.RIGHT_EYE_INNER
]

def get_skin_tone_name(h, s, v):
    """Maps averaged HSV values (0-255 range) to a descriptive skin tone name."""
    V_norm = v * 100 / 255 
    S_norm = s * 100 / 255

    if V_norm < 30: return "Deep Brown/Black"
    if V_norm < 50:
        return "Dark" if S_norm < 25 else "Medium-Dark"
    if V_norm < 70:
        return "Medium" if S_norm < 20 else "Medium-Tan"
    if V_norm < 90:
        return "Light" if S_norm < 15 else "Fair/Pale"

    return "Very Light/White"


def get_person_skin_tone(image, landmarks, w, h):
    """Analyzes specific facial pixel areas for a robust skin tone reading."""
    if not landmarks or not landmarks.landmark:
        return "N/A"

    sample_colors = []
    
    for lm_enum in FACE_SAMPLE_POINTS:
        lm = landmarks.landmark[lm_enum]
        
        if lm.visibility > 0.8:
            px_x = int(lm.x * w)
            px_y = int(lm.y * h)
            
            sample_size = 5
            x_min = max(0, px_x - sample_size)
            x_max = min(w, px_x + sample_size)
            y_min = max(0, px_y - sample_size)
            y_max = min(h, px_y + sample_size)

            if x_max > x_min and y_max > y_min:
                sample_area = image[y_min:y_max, x_min:x_max]
                hsv_sample = cv2.cvtColor(sample_area, cv2.COLOR_BGR2HSV)
                
                avg_h, avg_s, avg_v = np.mean(hsv_sample, axis=(0, 1))
                sample_colors.append((avg_h, avg_s, avg_v))

    if not sample_colors:
        return "N/A"

    avg_h, avg_s, avg_v = np.mean(sample_colors, axis=0)
    
    return get_skin_tone_name(avg_h, avg_s, avg_v)