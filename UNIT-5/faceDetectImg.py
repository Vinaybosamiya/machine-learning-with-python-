import cv2

face_cs=cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
img =cv2.imread("img.jpg")
gry=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
face=face_cs.detectMultiScale(gry,scaleFactor=1.1,minNeighbors=5)
for (x,y,w,h) in face:
    cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
cv2.imshow("TEAM",img)
cv2.waitKey(0)
cv2.destroyAllWindows()
