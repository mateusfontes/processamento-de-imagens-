import cv2  # Importa a biblioteca OpenCV para processamento de imagens
import matplotlib.pyplot as plt  # Importa o matplotlib para exibir imagens

# Lê a imagem do arquivo "imagem.jpg" e armazena na variável img
img = cv2.imread('C:/Users/mts25/OneDrive/Documentos/estudo/python/visao_computacional/redes_neorais/letra_libras/a2.jpg')

# Converte a imagem colorida (BGR) para tons de cinza (escala de cinza)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Aplica um filtro Gaussiano para suavizar a imagem e reduzir ruídos
blurred = cv2.GaussianBlur(gray, (3, 5), 0)

# Aplica o detector de arestas Canny na imagem suavizada
# 100 é o limite inferior e 200 é o limite superior para detectar bordas
edges = cv2.Canny(blurred, 100, 100)

print(gray)
# Exibe a imagem resultante usando matplotlib em escala de cinza
plt.imshow(edges, cmap="gray")
plt.title("Arestas detectadas")  # Título da imagem exibida
plt.axis("off")  # Remove os eixos para uma visualização mais limpa
plt.show()  # Mostra a janela com a imagem de arestas detectadas