import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pyttsx3
import time

modelPath = 'C:/Users/aidou.DELL/Traffic-Sign-Recognition/03-Classification/Models'
model = keras.models.load_model(modelPath + '/TSModel6')

# ----------- Prétraitement pour classification ------------
def preprocessingImageToClassifier(image=None, imageSize=28, mu=89.77428691773054, std=70.85156431910688):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = cv2.resize(image, (imageSize, imageSize))
    image = (image - mu) / std
    image = image.reshape(1, imageSize, imageSize, 1)
    return image

def predict(sign):
    img = preprocessingImageToClassifier(sign, imageSize=28)
    return np.argmax(model.predict(img))

# Dictionnaire classe → [Nom, Signification]
labelToInfo = {
    0: ["Stop", "Arrêt obligatoire"],
    1: ["Do Not Enter", "Interdiction d'entrer"],
    2: ["Traffic Jam", "Embouteillage proche"],
    3: ["Yield", "Cédez le passage"],
    4: ["Avertissement", "Soyez attentif. Danger potentiel sur la route."],
    5: ["Interdiction", "Action interdite. Respectez les règles de circulation."],
    6: ["Obligation", "Action obligatoire. Veuillez suivre les instructions."],
    7: ["Priorité", "Respectez les règles de priorité sur la route."]
}


# Texte à dire pour chaque classe
labelToSpeech = {
    0: "Panneau Stop. Vous devez vous arreter.",
    1: "Interdiction d'entrer.",
    2: "Attention. Embouteillage proche.",
    3: "Cedez le passage."
}

# Initialisation du moteur vocal
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# ----------- Fonctions de détection d’image ------------
def returnRedness(img):
    yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    y, u, v = cv2.split(yuv)
    return v

def threshold(img, T=150):
    _, img = cv2.threshold(img, T, 255, cv2.THRESH_BINARY)
    return img 

def findContour(img):
    contours, _ = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def findBiggestContour(contours):
    c = [cv2.contourArea(i) for i in contours]
    return contours[c.index(max(c))]

def boundaryBox(img, contours):
    x, y, w, h = cv2.boundingRect(contours)
    img = cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    sign = img[y:(y+h), x:(x+w)]
    return img, sign

# ----------- Webcam loop ------------
cap = cv2.VideoCapture(0)
last_prediction = None
last_spoken_time = time.time()

while True:
    _, frame = cap.read()
    redness = returnRedness(frame)
    thresh = threshold(redness)
    
    try:
        contours = findContour(thresh)
        big = findBiggestContour(contours)

        if cv2.contourArea(big) > 3000:
            img, sign = boundaryBox(frame, big)
            pred = predict(sign)

            # Ne parle que si la prédiction change ou si > 5 sec
            if pred != last_prediction or time.time() - last_spoken_time > 5:
                detected_text = f"{labelToInfo[pred][0]} → {labelToInfo[pred][1]}"
                print("Now I see:", detected_text)
                engine.say(labelToSpeech[pred])
                engine.runAndWait()
                last_prediction = pred
                last_spoken_time = time.time()

            # Affichage sur l'image
            cv2.putText(img, f"{labelToInfo[pred][0]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(img, f"{labelToInfo[pred][1]}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow('frame', img)
            cv2.imshow('sign', sign)
        else:
            cv2.imshow('frame', frame)
    except:
        cv2.imshow('frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
