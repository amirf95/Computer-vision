import cv2
import os # Added missing import
from ultralytics import YOLO
from deepface import DeepFace
from collections import deque, Counter

# Load YOLO26 Pose
model = YOLO("yolo26n-pose.pt") 

# Database of known faces (.jpg files named after the person)
known_faces_db = "./Faces"
if not os.path.exists(known_faces_db):
    os.makedirs(known_faces_db)

cap = cv2.VideoCapture(0) # Using 1 for external, change to 0 for internal
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Link names to IDs and history
id_to_name = {}
posture_history = {}
WINDOW_SIZE = 8 
frame_count = 0 # To throttle facial recognition

def get_posture(kpts, bbox_height):
    try:
        # COCO Indices: 11/12 (Hips), 13/14 (Knees)
        l_hip, r_hip, l_knee, r_knee = kpts[11], kpts[12], kpts[13], kpts[14]
        if min(l_hip[2], r_hip[2], l_knee[2], r_knee[2]) < 0.5:
            return "UNKNOWN"

        avg_hip_y = (l_hip[1] + r_hip[1]) / 2
        avg_knee_y = (l_knee[1] + r_knee[1]) / 2
        ratio = abs(avg_hip_y - avg_knee_y) / bbox_height
        return "SITTING" if ratio < 0.15 else "STANDING"
    except:
        return "UNKNOWN"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # YOLO26 Tracking
    results = model.track(frame, persist=True, conf=0.5, verbose=False)

    for r in results:
        annotated_frame = r.plot(boxes=False) 
        
        if r.keypoints is None or r.boxes.id is None:
            continue
        
        track_ids = r.boxes.id.int().tolist()
        keypoints = r.keypoints.data 
        boxes = r.boxes.xyxy.int().tolist() 

        for i, tid in enumerate(track_ids):
            x1, y1, x2, y2 = boxes[i]
            bbox_h = abs(y2 - y1)
            
            # --- 1. POSTURE SMOOTHING ---
            current_posture = get_posture(keypoints[i], bbox_h)
            if tid not in posture_history:
                posture_history[tid] = deque(maxlen=WINDOW_SIZE)
            posture_history[tid].append(current_posture)
            smoothed = Counter(posture_history[tid]).most_common(1)[0][0]
            
            # --- 2. FACIAL RE-ID (Optimized) ---
            # Only attempt ID if we haven't found them yet AND every 30 frames
            if tid not in id_to_name or id_to_name[tid] in ["Searching...", "Unknown"]:
                if frame_count % 30 == 0:
                    # Crop head area using Nose (Keypoint 0)
                    nx, ny = int(keypoints[i][0][0]), int(keypoints[i][0][1])
                    face_crop = frame[max(0, ny-90):min(frame.shape[0], ny+90), 
                                      max(0, nx-90):min(frame.shape[1], nx+90)]
                    
                    if face_crop.size > 0:
                        try:
                            # Search the folder for a match
                            dfs = DeepFace.find(img_path=face_crop, db_path=known_faces_db, 
                                                model_name="VGG-Face", enforce_detection=False, silent=True)
                            if len(dfs) > 0 and not dfs[0].empty:
                                full_path = dfs[0].iloc[0]['identity']
                                id_to_name[tid] = os.path.basename(full_path).split('.')[0]
                            else:
                                id_to_name[tid] = "Unknown"
                        except:
                            id_to_name[tid] = "Searching..."
                else:
                    if tid not in id_to_name: id_to_name[tid] = "Searching..."
            
            name = id_to_name.get(tid, "Searching...")

            # --- 3. COLOR & DRAWING ---
            color = (0, 0, 255) if smoothed == "STANDING" else (0, 255, 0)
            if smoothed == "UNKNOWN": color = (0, 255, 255)

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 1)

            # Label text
            label = f"{name} | {smoothed}"
            (w, h_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            
            # Draw tab 30px above box
            cv2.rectangle(annotated_frame, (x1, y1 - 35), (x1 + w + 10, y1 - 10), color, -1)
            cv2.putText(annotated_frame, label, (x1 + 5, y1 - 17), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    cv2.imshow("YOLO26 + Face Re-ID Monitor", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()