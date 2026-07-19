import argparse
import sys
import os
import cv2


def detect_and_display(image, face_cascade):
    if image is None:
        print('Error: image is None')
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.imshow('img', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Face detection (image or camera)')
    parser.add_argument('-i', '--image', help='Path to image file', default='frnds.jpg')
    parser.add_argument('-c', '--cascade', help='Path to haarcascade xml', default='haarcascade_frontalface_default.xml')
    parser.add_argument('--camera', help='Use webcam instead of image', action='store_true')
    args = parser.parse_args()

    if not os.path.exists(args.cascade):
        print(f'Error: cascade file not found: {args.cascade}')
        sys.exit(1)

    face_cascade = cv2.CascadeClassifier(args.cascade)
    if face_cascade.empty():
        print('Error: failed to load cascade classifier')
        sys.exit(1)

    if args.camera:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print('Error: cannot open webcam')
            sys.exit(1)
        print('Press q to quit')
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Error: failed to read frame from camera')
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.imshow('camera', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        if not os.path.exists(args.image):
            print(f'Error: image file not found: {args.image}')
            sys.exit(1)
        img = cv2.imread(args.image)
        if img is None:
            print(f'Error: failed to read image: {args.image}')
            sys.exit(1)
        detect_and_display(img, face_cascade)


if __name__ == '__main__':
    main()