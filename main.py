import cv2
from detector import detect
from color_detection import detect_color

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    results = detect(frame)

    car_count = 0
    people_count = 0

    for box in results.boxes:
        cls = int(box.cls[0])
        label = results.names[cls]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "car":
            car_count += 1
            car_img = frame[y1:y2, x1:x2]

            color = detect_color(car_img)

            if color == "blue":
                box_color = (0, 0, 255)  # red
            else:
                box_color = (255, 0, 0)  # blue

        elif label == "person":
            people_count += 1
            box_color = (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    cv2.putText(frame, f"Cars: {car_count}", (20, 40), 0, 1, (0,255,0), 2)
    cv2.putText(frame, f"People: {people_count}", (20, 80), 0, 1, (0,255,0), 2)

    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()