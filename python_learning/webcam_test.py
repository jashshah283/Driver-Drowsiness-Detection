import cv2

# Open laptop webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access webcam")
    exit()

print("Webcam started successfully!")

while True:
    success, frame = camera.read()

    if not success:
        print("Unable to read camera")
        break

    cv2.imshow("My Laptop Webcam", frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()