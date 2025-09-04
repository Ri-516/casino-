import cv2
import pytesseract
import json
import re
from pathlib import Path
import time
import numpy as np
from collections import Counter

# If on Windows, set the Tesseract executable path if needed:
# pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

def dynamic_preprocess(img):
    """Preprocess image with dynamic sharpening & contrast based on ambient brightness."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = cv2.mean(gray)[0]

    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    # Denoise but keep edges
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Brightness-based sharpening
    if brightness < 80:
        kernel = np.array([[0, -1, 0],
                           [-1, 6, -1],
                           [0, -1, 0]])
    elif brightness > 180:
        kernel = np.array([[0, -0.5, 0],
                           [-0.5, 3, -0.5],
                           [0, -0.5, 0]])
    else:
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])

    gray = cv2.filter2D(gray, -1, kernel)

    # Threshold for OCR
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, 31, 10
    )

    return thresh

def extract_check_values(text):
    """Extract Check In and Check Out values from OCR text (digits only)."""
    data = {"Check In": None, "Check Out": None}

    check_in_match = re.search(r"Check\s*In\s*[:\-]?\s*(\d+)", text, re.IGNORECASE)
    if check_in_match:
        data["Check In"] = re.sub(r"\D", "", check_in_match.group(1))

    check_out_match = re.search(r"Check\s*Out\s*[:\-]?\s*(\d+)", text, re.IGNORECASE)
    if check_out_match:
        data["Check Out"] = re.sub(r"\D", "", check_out_match.group(1))

    return data

def capture_and_scan():
    # 🎥 Logitech Brio camera
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # Force 4K if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("❌ Could not open Logitech Brio webcam")
        return None

    print("📸 Scanning for Check In / Check Out values...")

    result = {"Check In": None, "Check Out": None}
    check_in_history, check_out_history = [], []

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    box_w, box_h = int(frame_width*0.6), int(frame_height*0.4)
    box_x, box_y = (frame_width - box_w)//2, (frame_height - box_h)//2

    # 🔴 Scanning line setup
    line_y = box_y
    direction = 1
    speed = 5

    output_file = Path("results.json")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # ROI box
        cv2.rectangle(frame, (box_x, box_y), (box_x+box_w, box_y+box_h), (0, 255, 0), 2)

        # 🔴 Scanning line
        cv2.line(frame, (box_x, line_y), (box_x+box_w, line_y), (0, 0, 255), 2)
        line_y += direction * speed
        if line_y >= box_y + box_h or line_y <= box_y:
            direction *= -1

        # Crop & upscale ROI
        cropped = frame[box_y:box_y+box_h, box_x:box_x+box_w]
        cropped = cv2.resize(cropped, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        processed = dynamic_preprocess(cropped)

        # OCR
        custom_config = r'--oem 3 --psm 6'
        text = pytesseract.image_to_string(processed, config=custom_config)

        values = extract_check_values(text)
        if values["Check In"]:
            check_in_history.append(values["Check In"])
            result["Check In"] = Counter(check_in_history).most_common(1)[0][0]
        if values["Check Out"]:
            check_out_history.append(values["Check Out"])
            result["Check Out"] = Counter(check_out_history).most_common(1)[0][0]

        # Show detected overlay
        cv2.putText(frame, f"In: {result['Check In'] or '-'}  Out: {result['Check Out'] or '-'}",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
        cv2.imshow("Check In/Out Scanner (Logitech Brio 4K)", frame)

        # ✅ Stop automatically when both values are found
        if result["Check In"] and result["Check Out"]:
            with open(output_file, "w") as f:
                json.dump(result, f, indent=2)
            print(f"\n✅ Final Detected Values: {result}")
            print(f"💾 Saved to {output_file.resolve()}")
            time.sleep(1)  # short delay to see result on screen
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return result

if __name__ == "__main__":
    detected = capture_and_scan()
    if not detected or not (detected["Check In"] and detected["Check Out"]):
        print("❌ Could not detect both Check In and Check Out values. Try again with clearer view.")
