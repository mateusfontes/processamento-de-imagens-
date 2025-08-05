import cv2
import matplotlib.pyplot as plt

# Inicializando o detector HOG + SVM
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Carregar a imagem (use o caminho para sua imagem local)
image = cv2.imread('C:/Users/mts25/OneDrive/Documentos/estudo/python/visao_computacional/Arquivos/Images/pedestre.jpeg')  # Lê a imagem do arquivo

# Redimensionar para melhorar desempenho, se necessário
image = cv2.resize(image, (800, 600))

# Detectar pedestres na imagem
(rects, weights) = hog.detectMultiScale(
    image,
    winStride=(4, 4),    # Passo menor para maior precisão
    padding=(8, 8),      # Margem da janela
    scale=1.05           # Escala da pirâmide (ajustada para boa performance)
)

# Desenhar retângulos nas detecções
for (x, y, w, h) in rects:
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Exibir a imagem com os pedestres detectados
plt.figure(figsize=(10, 7))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()
