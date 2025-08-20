import time
import os
import cv2
import pytesseract
from ultralytics import YOLO

os.system('cls' if os.name == 'nt' else 'clear')

print("+-----------------------------------------+")
print("| _  __           _   _ _____ ____ __  __ |")
print("|| |/ /__ _  __ _| \ | | ____/ ___|  \/  ||")
print("|| ' // _` |/ _` |  \| |  _|| |  _| |\/| ||")
print("|| . \ (_| | (_| | |\  | |__| |_| | |  | ||")
print("||_|\_\__,_|\__,_|_| \_|_____\____|_|  |_||")
print("+-----------------------------------------+")

print("***********************************")
print("      Plaka Tanima Sistemi")
print("***********************************")
print(" ")

animation = ["▰▱▱▱▱", "▰▰▱▱▱", "▰▰▰▱▱", "▰▰▰▰▱", "▰▰▰▰▰"]
for i in range(len(animation)):
    time.sleep(0.3)
    print(f"\rYükleniyor... {animation[i]}", end="")

print("\n")
print("***********************************")
print("       Coded by KaanToktas         ")
print("***********************************")

time.sleep(3)

model = YOLO("yolov8n.pt")

def clean_plate_text(text):
    text = text.strip()
    cleaned_text = text.replace('O', '0').replace('I', '1').replace('B', '8')
    cleaned_text = ''.join(e for e in cleaned_text if e.isalnum())
    
    is_valid = len(cleaned_text) > 4 and len(cleaned_text) < 10 and any(c.isalpha() for c in cleaned_text) and any(c.isdigit() for c in cleaned_text)
    return cleaned_text if is_valid else None

cap = cv2.VideoCapture(0) 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            if class_name in ["car", "truck", "bus"]:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                car_roi = frame[int(y1):int(y2), int(x1):int(x2)]

                gray_roi = cv2.cvtColor(car_roi, cv2.COLOR_BGR2GRAY)
                text = pytesseract.image_to_string(gray_roi, config='--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
                
                final_plate = clean_plate_text(text)
                
                if final_plate:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, final_plate, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Plaka Tanima Sistemi (YOLO)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()