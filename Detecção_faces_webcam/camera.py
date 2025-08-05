import cv2

# Carrega o classificador de faces Haar Cascade
face_detector = cv2.CascadeClassifier('python/visao_computacional/Arquivos/Cascades/haarcascade_frontalface_default.xml')

# Inicia captura da webcam
video_capture = cv2.VideoCapture(0)

while True:
    # Captura o frame da webcam
    ret, frame = video_capture.read()
    
    if not ret:
        print("Erro ao capturar frame")
        break

    # Inverte a imagem horizontalmente (efeito espelho)
    frame = cv2.flip(frame, 1)

    # Converte para tons de cinza
    image_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detecta as faces
    detections = face_detector.detectMultiScale(image_gray, minSize=(100, 100), minNeighbors=5)

    # Desenha os retângulos ao redor das faces
    for (x, y, w, h) in detections:
        print(w, h)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Mostra o resultado
    cv2.imshow('Video', frame)

    # Sai do loop se apertar 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Libera a câmera e fecha as janelas
video_capture.release()
cv2.destroyAllWindows()
