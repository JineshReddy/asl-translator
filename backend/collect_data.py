import cv2
import os
import mediapipe as mp
import numpy as np
import time

print("--- ASL Dataset Collector ---")

# Setup MediaPipe 
# Note: Since the newer mediapipe tasks API can be complex locally, we will try standard mp.solutions
# If it fails due to Py 3.13, you might need a different version of Python!
try:
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
except AttributeError:
    print("WARNING: MediaPipe Python has a bug on some versions of Python 3.13 regarding mp.solutions.")
    print("To run this data collector smoothly, you may need Python 3.11 or 3.12.")
    exit(1)

# Ensure data directory exists
if not os.path.exists("dataset.csv"):
    with open("dataset.csv", "w") as f:
        # Create header
        header = ["label"] + [f"lm_{i}" for i in range(63)]
        f.write(",".join(header) + "\n")

print("Activating Camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("\n--- INSTRUCTIONS ---")
print("1. Press 'A', 'B', 'c' etc to record frames for that letter.")
print("2. Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.flip(frame, 1) # Mirror
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(rgb_frame)
    
    # Draw hand
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
    cv2.imshow("Data Collector", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key != 255: # If any other key is pressed (a letter)
        label = chr(key).upper()
        if label.isalpha():
            if results.multi_hand_landmarks:
                print(f"Recorded frame for letter: {label}")
                # Save data
                lm_list = []
                for lm in results.multi_hand_landmarks[0].landmark:
                    lm_list.extend([lm.x, lm.y, lm.z])
                    
                with open("dataset.csv", "a") as f:
                    data_str = ",".join(map(str, [label] + lm_list))
                    f.write(data_str + "\n")
            else:
                print(f"Could not see hand for letter {label}")

cap.release()
cv2.destroyAllWindows()
