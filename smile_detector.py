import cv2

cap = cv2.VideoCapture(1)

while True:
    isTrue,frame = cap.read()
    gframe = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier("C:/Users/easha/Desktop/Python works/cv2/haar_face.xml")

    faces = face_cascade.detectMultiScale(gframe,scaleFactor = 1.1,minNeighbors = 6)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),thickness = 2)
        groi = gframe[y:y+h,x:x+w]
        roi = frame[y:y+h,x:x+w]

        smile_cascade = cv2.CascadeClassifier("C:/Users/easha/Desktop/Python works/cv2/haar_cascade_smile.xml")
        smiles = smile_cascade.detectMultiScale(groi,scaleFactor = 1.4,minNeighbors = 15)

        for (a,b,m,n) in smiles:
            cv2.rectangle(roi,(a,b),(a+m,b+n),(0,255,0),thickness = 3)
            cv2.putText(frame,'Smiling',(x+a,y+b-10),cv2.FONT_HERSHEY_TRIPLEX,fontScale = 0.5,thickness = 1,color = (0,255,0))
            break

    cv2.imshow('Smile Detector',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()