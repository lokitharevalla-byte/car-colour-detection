import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk

from detector import detect
from color_detection import detect_color

cap = None  # global video capture


def open_video():
    global cap

    path = filedialog.askopenfilename(
        filetypes=[("Video files", "*.mp4 *.avi")]
    )

    if not path:
        messagebox.showwarning("Warning", "No file selected!")
        return

    print("Selected file:", path)

    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)

    if not cap.isOpened():
        messagebox.showerror("Error", "Unable to open video!")
        return

    play_video()


def play_video():
    global cap

    ret, frame = cap.read()

    if not ret:
        cap.release()
        return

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

        else:
            continue

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    # Show counts
    cv2.putText(frame, f"Cars: {car_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"People: {people_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Convert for GUI
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (600, 400))

    img = ImageTk.PhotoImage(Image.fromarray(frame_rgb))

    panel.config(image=img)
    panel.image = img

    root.after(10, play_video)


def use_webcam():
    global cap
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        messagebox.showerror("Error", "Unable to open webcam!")
        return

    play_video()


# GUI setup
root = tk.Tk()
root.title("Car Colour Detection System")
root.geometry("650x500")

btn1 = tk.Button(root, text="Upload Video", command=open_video)
btn1.pack(pady=10)

btn2 = tk.Button(root, text="Use Webcam", command=use_webcam)
btn2.pack(pady=10)

panel = tk.Label(root)
panel.pack()

root.mainloop()