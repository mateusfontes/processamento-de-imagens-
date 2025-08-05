import cv2 

def carregar_imagem(caminho):
    imagem = cv2.imread(caminho)
    if imagem is None:
        return ("imagem ou caminho invalido")
    else:
        return imagem

def detectar_corpo_inteiro(imagem):
    #redimencionar a imagem
    img_redefinida = cv2.resize(imagem, (300, 600))

    # carrega o classificador de corpopredefinido (haarcascade_fullbody.xml)
    detector_corpo = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')

    # converte a imgem colorida para cinza 
    cinza = cv2.cvtColor(img_redefinida, cv2.COLOR_BGR2GRAY)

    # detecta a quantidade de corpos na imagem 
    quantidade_corpo = detector_corpo.detectMultiScale(cinza, scaleFactor= 1.1, minNeighbors= 5)

    # desenha o retangulo ao redor do corpo
    for (x, y, w, h) in quantidade_corpo:
        cv2.rectangle(img_redefinida, (x, y), (x + w, y + h), (0, 0, 0), 2)

    return img_redefinida
