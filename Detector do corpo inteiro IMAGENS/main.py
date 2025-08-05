import cv2 #impotando a biblioteca

from funcoes import carregar_imagem, detectar_corpo_inteiro

def main():
    img = carregar_imagem('C:/Users/mts25/OneDrive/Documentos/estudo/python/visao_computacional/Arquivos/Images/mulher.jpg')

    # A função isinstance serve para verificar se determinada variavel ou retorno de uma função e se
    # realmente o tipo que esta sendo passadado
    if isinstance(img, str):
        print(img)  # mensagem de erro
        return

    corpo_detectado = detectar_corpo_inteiro(img)
    
    cv2.imshow('corpo detectado', corpo_detectado) # exibe a imagem final 
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()