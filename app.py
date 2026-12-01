import os
import time
from datetime import datetime
import cv2
import numpy as np

# Configuration and Paths
MODEL_PATH = "emotion-ferplus-8.onnx"
CASCADE_PATH = "haarcascade_frontalface_default.xml"
SCREENSHOT_DIR = "screenshots"

# Ensure screenshots folder exists
if not os.path.exists(SCREENSHOT_DIR):
    os.makedirs(SCREENSHOT_DIR)

# Emotion Mapping & Retro UI Style Settings
# BGR color system: (Blue, Green, Red)
EMOTIONS = {
    "Neutral":   {"index": 0, "color": (240, 240, 240), "symbol": "[-_-]"}, # Bright Off-White
    "Happiness": {"index": 1, "color": (0, 255, 127),   "symbol": "[^_^]"}, # Spring Green
    "Surprise":  {"index": 2, "color": (0, 215, 255),   "symbol": "[o_o]"}, # Neon Gold
    "Sadness":   {"index": 3, "color": (255, 150, 50),  "symbol": "[;_;]"}, # Ocean Blue
    "Anger":     {"index": 4, "color": (0, 0, 255),     "symbol": "[>_<]"}, # Crimson Red
    "Disgust":   {"index": 5, "color": (34, 139, 34),   "symbol": "[x_x]"}, # Forest Green
    "Fear":      {"index": 6, "color": (200, 50, 200),  "symbol": "[S.O.S]"}, # Electric Purple
    "Contempt":  {"index": 7, "color": (60, 20, 220),   "symbol": "[-_~]"}  # Warm Brown/Red
}

EMOTION_LIST = list(EMOTIONS.keys())

def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=1, keepdims=True)

def draw_hud_box(img, x, y, w, h, color, label, confidence, symbol):
    """Draw a retro-futuristic HUD corner bracket frame with semi-transparent face fill."""
    thickness = 2
    length = min(30, int(w * 0.2))
    
    # 1. Corner brackets
    # Top-Left
    cv2.line(img, (x, y), (x + length, y), color, thickness)
    cv2.line(img, (x, y), (x, y + length), color, thickness)
    # Top-Right
    cv2.line(img, (x + w, y), (x + w - length, y), color, thickness)
    cv2.line(img, (x + w, y), (x + w, y + length), color, thickness)
    # Bottom-Left
    cv2.line(img, (x, y + h), (x + length, y + h), color, thickness)
    cv2.line(img, (x, y + h), (x, y + h - length), color, thickness)
    # Bottom-Right
    cv2.line(img, (x + w, y + h), (x + w - length, y + h), color, thickness)
    cv2.line(img, (x + w, y + h), (x + w, y + h - length), color, thickness)

    # 2. Semi-transparent background inside box
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, 0.04, img, 0.96, 0, img)

    # 3. Label tag banner at top
    tag_h = 24
    tag_w = max(140, int(w * 0.7))
    tag_y_start = y - tag_h if y - tag_h > 10 else y + h
    
    tag_overlay = img.copy()
    cv2.rectangle(tag_overlay, (x, tag_y_start), (x + tag_w, tag_y_start + tag_h), (20, 20, 20), -1)
    cv2.addWeighted(tag_overlay, 0.8, img, 0.2, 0, img)
    cv2.rectangle(img, (x, tag_y_start), (x + tag_w, tag_y_start + tag_h), color, 1)

    # Label text
    text = f"{symbol} {label} {int(confidence * 100)}%"
    cv2.putText(img, text, (x + 8, tag_y_start + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

def draw_hud_sidebar(img, probabilities, active_idx):
    """Draw a dark HUD side panel displaying confidence logs for all emotions."""
    height, width, _ = img.shape
    sidebar_w = 260
    sidebar_x = width - sidebar_w - 20
    sidebar_y = 60
    
    # 1. Dark semi-transparent sidebar container
    overlay = img.copy()
    cv2.rectangle(overlay, (sidebar_x, sidebar_y), (sidebar_x + sidebar_w, sidebar_y + 320), (15, 10, 10), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
    # Cyan neon border
    cv2.rectangle(img, (sidebar_x, sidebar_y), (sidebar_x + sidebar_w, sidebar_y + 320), (255, 255, 0), 1)

    # Title
    cv2.putText(img, "REAL-TIME LOGIC ANALYSIS", (sidebar_x + 15, sidebar_y + 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, (sidebar_x + 15, sidebar_y + 35), (sidebar_x + sidebar_w - 15, sidebar_y + 35), (100, 100, 100), 1)

    # Draw progress bar for each emotion
    y_offset = sidebar_y + 60
    for name, info in EMOTIONS.items():
        idx = info["index"]
        color = info["color"]
        symbol = info["symbol"]
        prob = probabilities[idx]

        # Highlight current active emotion
        is_active = (idx == active_idx)
        text_color = color if is_active else (180, 180, 180)
        font_scale = 0.45 if is_active else 0.4
        thickness = 2 if is_active else 1

        # Text label
        label = f"{symbol} {name}"
        cv2.putText(img, label, (sidebar_x + 15, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)

        # Bar bg & fill
        bar_x = sidebar_x + 115
        bar_w_max = 100
        bar_h = 10
        cv2.rectangle(img, (bar_x, y_offset - 8), (bar_x + bar_w_max, y_offset - 8 + bar_h), (50, 50, 50), -1)
        
        bar_fill_w = int(prob * bar_w_max)
        if bar_fill_w > 0:
            cv2.rectangle(img, (bar_x, y_offset - 8), (bar_x + bar_fill_w, y_offset - 8 + bar_h), color, -1)

        # Percentage text
        pct_text = f"{int(prob * 100)}%"
        cv2.putText(img, pct_text, (bar_x + bar_w_max + 8, y_offset), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, text_color, 1, cv2.LINE_AA)

        y_offset += 32

def draw_system_status(img, fps, latency, show_hud, status_msg, status_msg_time):
    """Draw system details like FPS, latency, keyboard commands, and status messages."""
    height, width, _ = img.shape
    
    # 1. Top-left Info Panel (System Stats)
    stats_overlay = img.copy()
    cv2.rectangle(stats_overlay, (15, 15), (200, 65), (20, 20, 20), -1)
    cv2.addWeighted(stats_overlay, 0.7, img, 0.3, 0, img)
    cv2.rectangle(img, (15, 15), (200, 65), (0, 255, 255), 1) # Yellow-green cyan border
    
    cv2.putText(img, "SYS.CORE: ACTIVE", (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 127), 1, cv2.LINE_AA)
    cv2.putText(img, f"FPS: {fps:.1f}", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"LATENCY: {latency:.1f} ms", (100, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    # 2. Bottom Status Bar (Full Width)
    status_h = 30
    status_overlay = img.copy()
    cv2.rectangle(status_overlay, (0, height - status_h), (width, height), (10, 10, 10), -1)
    cv2.addWeighted(status_overlay, 0.8, img, 0.2, 0, img)
    cv2.line(img, (0, height - status_h), (width, height - status_h), (100, 100, 100), 1)

    # Keyboard configuration tips
    tips = "[Q] Quit  |  [H] Toggle HUD  |  [S] Save Frame"
    cv2.putText(img, tips, (20, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)

    # Dynamic status message if recently active (within 3 seconds)
    if time.time() - status_msg_time < 3.0:
        cv2.putText(img, f">> {status_msg.upper()}", (width - 250, height - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(img, ">> ENGINE: ONLINE", (width - 150, height - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 127), 1, cv2.LINE_AA)

def main():
    print("\n==============================================")
    print("      FACE REACTION DETECTION ENGINE          ")
    print("==============================================\n")
    
    # 1. Check for model files
    if not os.path.exists(MODEL_PATH) or not os.path.exists(CASCADE_PATH):
        print(f"[-] ERROR: Required model files are missing.")
        print(f"    - '{MODEL_PATH}'")
        print(f"    - '{CASCADE_PATH}'")
        print("Please run `python download_models.py` first to retrieve them.\n")
        return

    # 2. Initialize Face Cascade and Emotion ONNX DNN Model
    print("[+] Loading Face Detection Cascade Classifier...")
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    
    print("[+] Loading Pre-trained ONNX Emotion recognition model...")
    try:
        net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    except Exception as e:
        print(f"[-] ERROR: Failed to load ONNX model. {e}")
        return

    # 3. Setup Webcam Video Capture
    print("[+] Initializing camera stream...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[-] ERROR: Could not access the webcam.")
        print("    Please verify that your webcam is connected and not in use by another app.\n")
        return

    # Warmup and set window parameters
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Variables for stats & controls
    fps = 0.0
    latency = 0.0
    frame_count = 0
    start_time = time.time()
    
    show_hud = True
    status_msg = "Engine Started"
    status_msg_time = time.time()

    print("\n[+] System running! Opening camera display window...")
    print("    - Press [Q] inside the window to Exit.")
    print("    - Press [H] to toggle the side analysis panel.")
    print("    - Press [S] to capture a snapshot of the reaction.\n")

    while True:
        loop_start = time.time()
        
        # Read camera frame
        ret, frame = cap.read()
        if not ret:
            print("[-] Error reading frame from webcam. Exiting...")
            break

        # Horizontal flip for mirroring effect (feels more natural for user interaction)
        frame = cv2.flip(frame, 1)
        
        # Convert to Grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in frame
        # scaleFactor=1.1, minNeighbors=5 to balance speed and accuracy
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        
        inference_start = time.time()
        active_face_processed = False
        
        for (x, y, w, h) in faces:
            # Only process the first face to prevent lag in real-time display
            if active_face_processed:
                # Draw standard boxes for secondary faces to keep them framed
                cv2.rectangle(frame, (x, y), (x + w, y + h), (120, 120, 120), 1)
                continue
                
            # Extract face Region of Interest (ROI)
            face_roi = gray[y:y+h, x:x+w]
            
            # Preprocess face ROI for the ONNX model
            # 1. Resize to 64x64
            face_resized = cv2.resize(face_roi, (64, 64))
            
            # 2. Reshape into blob expected by ONNX Model: shape (1, 1, 64, 64)
            # scale=1.0 because model expects 0-255 inputs
            blob = cv2.dnn.blobFromImage(face_resized, scalefactor=1.0, size=(64, 64), mean=0, swapRB=False, crop=False)
            
            # 3. Perform network inference
            net.setInput(blob)
            preds = net.forward()
            
            # 4. Softmax probability output
            probs = softmax(preds)[0]
            
            # 5. Extract dominant emotion
            dominant_idx = int(np.argmax(probs))
            dominant_emotion = EMOTION_LIST[dominant_idx]
            dominant_confidence = probs[dominant_idx]
            
            # Draw HUD elements for this primary face
            theme = EMOTIONS[dominant_emotion]
            draw_hud_box(frame, x, y, w, h, theme["color"], dominant_emotion, dominant_confidence, theme["symbol"])
            
            if show_hud:
                # Draw sidebar metrics for this primary face
                draw_hud_sidebar(frame, probs, dominant_idx)
                
            active_face_processed = True
            
        latency = (time.time() - inference_start) * 1000.0 if active_face_processed else 0.0
        
        # Calculate Frame Rate (FPS)
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            start_time = time.time()
            
        # Draw stats and keyboard guide
        draw_system_status(frame, fps, latency, show_hud, status_msg, status_msg_time)
        
        # Display the result frame
        cv2.imshow("Human Face Reaction Detector", frame)
        
        # Handle key events
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('h') or key == ord('H'):
            show_hud = not show_hud
            status_msg = "HUD Panel Toggled"
            status_msg_time = time.time()
        elif key == ord('s') or key == ord('S'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(SCREENSHOT_DIR, f"reaction_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            status_msg = f"Saved: {os.path.basename(filename)}"
            status_msg_time = time.time()

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("[+] Session closed. Goodbye!")

if __name__ == "__main__":
    main()
