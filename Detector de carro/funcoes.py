import cv2
import matplotlib.pyplot as plt

# Carregar o classificador pré-treinado para carros (Haar Cascade)
car_cascade = cv2.CascadeClassifier('C:/Users/mts25/OneDrive/Documentos/estudo/python/visao_computacional/Arquivos/Cascades/cars.xml')


# Carregar a imagem
imagem = cv2.imread('python/visao_computacional/Arquivos/Images/carros.jpg')
imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

# Detectar os carros na imagem
carros = car_cascade.detectMultiScale(imagem_cinza, scaleFactor=1.01, minNeighbors=10)

# Desenhar retângulos nos carros detectados
for (x, y, w, h) in carros:
    cv2.rectangle(imagem, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Exibir a imagem com carros detectados
plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB))
plt.title('Carros Detectados')
plt.axis('off')
plt.show()
