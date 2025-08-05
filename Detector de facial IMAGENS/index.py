import cv2  # Importa a biblioteca OpenCV para processamento de imagens

# Carrega o classificador Haar Cascade pré-treinado para detecção de rostos frontais
# Esse arquivo XML já vem com o OpenCV e contém os dados treinados para reconhecer rostos
detector_facial = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Carrega o classificador Haar Cascade pré-treinado para detecção de olhos
detector_olhos =cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Carrega o classificador Haar Cascade pré-treinado para detecção de boca
detector_boca = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_mcs_mouth.xml')

# Carrega uma imagem a partir do caminho especificado
img = cv2.imread("C:/Users/mts25/OneDrive/Documentos/estudo/python/visao_computacional/Arquivos/Images/people1.jpg")

# Verifica se a imagem foi carregada corretamente
if img is None:
    print("Erro ao carregar a imagem.")
else:
    # Redimensiona a imagem para facilitar a visualização e melhorar o desempenho
    img = cv2.resize(img, (1100, 800))

    # Converte a imagem colorida (BGR) para escala de cinza
    # O classificador Haar funciona melhor com imagens em tons de cinza
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # comando para detectara quantidade de  rostos 
    rostos = detector_facial.detectMultiScale(cinza, scaleFactor= 1.09, minNeighbors= 20)

    #comando para detectara quantidade de  olhos 
    deteccoes_olhos = detector_olhos.detectMultiScale(cinza, scaleFactor= 1.01, minNeighbors= 100)

    #comando para detectar a quantidade de boca
    deteccoes_boca = detector_boca.detectMultiScale(cinza, scaleFactor= 1.1, minNeighbors= 100)

    for (x, y, w, h) in deteccoes_olhos:
        # Desenha retangulos pretos ao redor dos olhos
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 2)

    for (x, y, w, h) in rostos:
        # Desenha um retângulo amarelo ao redor do rosto
        cv2.rectangle(img, (x, y), (x + w, y + h), (255 , 255, 0), 2)
    
    for (x, y, w, h) in deteccoes_boca:
        cv2.rectangle(img, (x, y), (x + w, y + h), (245 , 66, 245), 2)

# Mostra a imagem com os rostos detectados
cv2.imshow("Rostos Detectados", img)

# Aguarda uma tecla ser pressionada
cv2.waitKey(0)
