import cv2

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("Camera not opened!")
    exit()

print("Camera connected!")

while True:
    success, frame = camera.read()

    if not success:
        print("Frame not received!")
        break

    print("Brightness:", frame.mean())

    cv2.imshow("Live Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()