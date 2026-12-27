import cv2

face_cs = cv2.CascadeClassifier("D:/BCA/Python/A/UNIT-5/haarcascade_frontalface_default.xml")
# Start webcam (0 = default camera)
cap = cv2.VideoCapture(0)

while True:
    # Read frame from camera
    ret, img = cap.read()
    # Convert to grayscale
    gry = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Detect faces
    face = face_cs.detectMultiScale(gry,scaleFactor=1.1,minNeighbors=5)
    # Draw rectangles
    for (x, y, w, h) in face:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # Show output
    cv2.imshow("LIVE FACE DETECTION", img)
    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# Release camera & close windows
cap.release()
cv2.destroyAllWindows()