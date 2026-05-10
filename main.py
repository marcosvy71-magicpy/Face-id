import cv2
import os
import numpy as np
import mysql.connector
import json
from conexao import conectar

EXTENSOES_IMAGEM = [".jpg", ".jpeg", ".png"]

cap = cv2.VideoCapture(0)

# Pasta original
nome_pessoa = ""
nome_pessoa = input()
def salvar_pessoa(nome):
    conn = conectar()
    cursor = conn.cursor()

    sql = "INSERT IGNORE INTO pessoas (nome, criado_em, ativo) VALUES (%s, NOW(), TRUE)"
    cursor.execute(sql, (nome,))
    conn.commit()

    cursor.close()
    conn.close()

salvar_pessoa(nome_pessoa)
pasta = f"pessoas/{nome_pessoa}"
os.makedirs(pasta, exist_ok=True)

# Carrega o modelo de embeddings da OpenFace
embedder = cv2.dnn.readNetFromTorch("openface_nn4.small2.v1.t7")

# Pasta onde vão ficar as imagens aumentadas
pasta_aug = f"pessoas/{nome_pessoa}/{nome_pessoa}_aug"
os.makedirs(pasta_aug, exist_ok=True)

# Pasta onde os embeddings vão ficar
pasta_embeddings = f"pessoas/{nome_pessoa}/{nome_pessoa}_embeddings"
os.makedirs(pasta_embeddings, exist_ok=True)  # cria a pasta se não existir

contador = 0

# Carrega o classificador de rosto pré-treinado
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detecta rostos
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # Recorta e mostra o primeiro rosto detectado
    for (x, y, w, h) in faces:
        rosto = frame[y:y+h, x:x+w]
        cv2.imshow("Rosto", rosto)
        break  # mostra apenas o primeiro rosto detectado

    tecla = cv2.waitKey(1) & 0xFF

    # Salva a foto quando apertar 'c'
    if tecla == ord('c') and len(faces) > 0:
        caminho = f"{pasta}/foto_{contador}.jpg"
        cv2.imwrite(caminho, rosto)
        print(f"Foto {contador} salva!")
        contador += 1

    if contador == 3 or tecla == 27:  # para ao salvar 3 fotos ou apertar ESC
        break


def augmentation(pasta, pasta_aug):
    fotos = os.listdir(pasta)
    os.makedirs(pasta_aug, exist_ok=True)

    for foto in fotos:
        caminho = os.path.join(pasta, foto)
        img = cv2.imread(caminho)

        if img is None:
            continue  # pula se não conseguir ler a imagem

        # 1. Flip horizontal
        flip_h = cv2.flip(img, 1)
        cv2.imwrite(os.path.join(pasta_aug, foto.replace(".jpg", "_flip.jpg")), flip_h)

        # 2. Rotação 15° e -15°
        (h, w) = img.shape[:2]
        for angle in [15, -15]:
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h))
            cv2.imwrite(os.path.join(pasta_aug, foto.replace(".jpg", f"_rot{angle}.jpg")), rotated)

        # 3. Ajuste de brilho (+30 e -30)
        for delta in [30, -30]:
            bright = cv2.convertScaleAbs(img, alpha=1.0, beta=delta)
            cv2.imwrite(os.path.join(pasta_aug, foto.replace(".jpg", f"_bright{delta}.jpg")), bright)
augmentation(f"pessoas/{nome_pessoa}", f"pessoas/{nome_pessoa}/{nome_pessoa}_aug")

# Função para gerar embedding
def gerar_embedding(img):
    # Redimensiona para 96x96 (padrão OpenFace)
    face_blob = cv2.dnn.blobFromImage(img, 1.0/255, (96, 96), (0, 0, 0), swapRB=True, crop=True)
    embedder.setInput(face_blob)
    vec = embedder.forward()
    print(vec.flatten())
    return vec.flatten()  # retorna vetor 128D


# Loop pelas imagens originais e augmentadas
embeddings = []
nomes = []



for pasta_atual in [pasta, pasta_aug]:
    for foto in os.listdir(pasta_atual):
        if not any(foto.lower().endswith(ext) for ext in EXTENSOES_IMAGEM):
            continue  # ignora pastas ou arquivos que não sejam imagens
        caminho = os.path.join(pasta_atual, foto)
        img = cv2.imread(caminho)
        if img is None:
            continue
        emb = gerar_embedding(img)
        embeddings.append(emb)
        nomes.append(foto)

def salvar_embedding(nome, vetor):
    conn = conectar()
    cursor = conn.cursor()

    vetor_str = json.dumps(vetor.tolist())

    sql = "INSERT INTO embeddings (id, vetor, nome) VALUES (NULL, %s, %s)"
    cursor.execute(sql, (vetor_str, nome))

    conn.commit()
    cursor.close()
    conn.close()


embedding_medio = np.mean(embeddings, axis=0)
salvar_embedding(nome_pessoa, embedding_medio)


print(f"Salvos {len(embeddings)} embeddings no banco 🔥")



cap.release()
cv2.destroyAllWindows()
