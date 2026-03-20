import cv2
import os

font                   = cv2.FONT_HERSHEY_SIMPLEX
bottomLeftCornerOfText = (10, 25)
fontScale              = 1
fontColor              = (255, 255, 255)
lineType               = 2

print('Input image class index: ', end = '')
class_index = str(input())

print('Input maximum image number of class {}: '.format(class_index), end = '')
max_image_num = input()

model_bin = "./models/models/face_detector/opencv_face_detector_uint8.pb"
config_text = "./models/models/face_detector/opencv_face_detector.pbtxt"

net_face = cv2.dnn.readNetFromTensorflow(model_bin, config = config_text)

folder_path = os.path.join('selfpick/train', str(class_index))
if not os.path.exists(folder_path):
    os.mkdir(folder_path)

i = 0
while (True):
    frame = cv2.imread('.\\data\\' + class_index + '\\' + class_index + '_' + str(i) + '.png')
    if frame is None:
        i += 1
        continue
    h, w, c = frame.shape
    blobImage = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False);
    net_face.setInput(blobImage)
    cvOut = net_face.forward()

    for detection in cvOut[0, 0, :, :]:
        score = float(detection[2])
        objIndex = int(detection[1])
        if score > 0.5:
            left = int(detection[3] * w)
            top = int(detection[4] * h)
            right = int(detection[5] * w)
            bottom = int(detection[6] * h)
        
            saved_file_path = os.path.join(folder_path, 'image_' + str(i) + '.png')
            pic = frame[top:bottom, left:right]
            try:
                resized = cv2.resize(pic, (240, 320))
            except BaseException:
                i += 1
                continue
            cv2.imwrite(saved_file_path, resized)
            # img = cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2)

            cv2.putText(frame, 'Image: ' + str(i),
                bottomLeftCornerOfText,
                font,
                fontScale,
                fontColor,
                lineType)

    # cv2.imshow('frame', frame)
    cv2.waitKey(1)
    i += 1
    print('completed: ' + str(i))

    if cv2.waitKey(1) == 27 or i >= int(max_image_num):
        break

cv2.destroyAllWindows()