import os
import cv2
import numpy as np
import mediapipe as mp
import requests
from time import time

# ---------------- TELEGRAM FUNCTION ---------------- #

def send_telegram_alert(image_path):

    bot_token = "8762615581:AAEye7I_hwSgJwNZf27uS9LMCFAVKpbAWiM"   # 🔴 Replace with your token
    chat_id = "5024760399"           # Replace with your chat ID

    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"

    with open(image_path, "rb") as img:
        requests.post(
            url,
            data={
                "chat_id": chat_id,
                "caption": "🚨 Fall Detected! Immediate Attention Required!"
            },
            files={"photo": img}
        )


# ---------------- POSE DETECTION ---------------- #

previous_avg_shoulder_height = 0

def detectPose(frame, pose_model, display=True):
    modified_frame = frame.copy()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_model.process(frame_rgb)
    height, width, _ = frame.shape
    landmarks = []

    if results.pose_landmarks:
        for landmark in results.pose_landmarks.landmark:
            landmarks.append((
                int(landmark.x * width),
                int(landmark.y * height),
                (landmark.z * width)
            ))

        connections = mp.solutions.pose.POSE_CONNECTIONS
        for connection in connections:
            start_point = connection[0]
            end_point = connection[1]
            cv2.line(
                modified_frame,
                (landmarks[start_point][0], landmarks[start_point][1]),
                (landmarks[end_point][0], landmarks[end_point][1]),
                (0, 255, 0),
                3
            )
    else:
        return None, None

    if display:
        cv2.imshow('Pose Landmarks', modified_frame)

    return modified_frame, landmarks


def detectFall(landmarks, previous_avg_shoulder_height):

    left_shoulder_y = landmarks[11][1]
    right_shoulder_y = landmarks[12][1]

    avg_shoulder_y = (left_shoulder_y + right_shoulder_y) / 2

    if previous_avg_shoulder_height == 0:
        return False, avg_shoulder_y

    fall_threshold = previous_avg_shoulder_height * 1.5
    print(previous_avg_shoulder_height, avg_shoulder_y)

    if avg_shoulder_y > fall_threshold:
        return True, avg_shoulder_y
    else:
        return False, avg_shoulder_y


# ---------------- INITIALIZE SYSTEM ---------------- #

pose_video = mp.solutions.pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.7,
    model_complexity=2
)

video = cv2.VideoCapture(0)

video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

time1 = 0
fall_detected = False
alert_sent = False


# ---------------- MAIN LOOP ---------------- #

while video.isOpened():

    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    modified_frame, landmarks = detectPose(frame, pose_video, display=True)

    time2 = time()

    if (time2 - time1) > 2:

        if landmarks is not None:

            fall_detected, previous_avg_shoulder_height = detectFall(
                landmarks,
                previous_avg_shoulder_height
            )

            # ---- FALL ALERT ---- #
            if fall_detected and not alert_sent:
                print("Fall detected!")

                image_path = "fall_detected.jpg"
                cv2.imwrite(image_path, frame)

                send_telegram_alert(image_path)

                alert_sent = True

            if not fall_detected:
                alert_sent = False

        time1 = time2

    # Show Alert on Screen
    if alert_sent:
        cv2.putText(
            frame,
            "FALL DETECTED!",
            (50, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            4
        )

    cv2.imshow("Fall Detection Alert", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()