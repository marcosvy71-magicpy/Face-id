import cv2
import numpy as np
import json
from conexao import conectar

# =======================
# CARREGAR EMBEDDINGS DO BANCO
# =======================
embeddings_aut = []
nomes_aut = []

conn = conectar()
cursor = conn.cursor()

cursor.execute("SELECT nome, vetor FROM embeddings")

for nome, vetor_str in cursor.fetchall():
    try:
        vetor = np.array(json.loads(vetor_str), dtype="float32").flatten()
        embeddings_aut.append(vetor)
        nomes_aut.append(nome)
    except:
        print("Erro ao converter vetor:", nome)

cursor.close()
conn.close()

print(f"Carregados embeddings de {len(nomes_aut)} rostos")

# =======================
# MODELOS
# =======================
embedder = cv2.dnn.readNetFromTorch("openface_nn4.small2.v1.t7")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =======================
# FUNÇÕES
# =======================
def gerar_embedding(img):
    face_blob = cv2.dnn.blobFromImage(
        img, 1.0/255, (96, 96), (0, 0, 0), swapRB=True, crop=True
    )
    embedder.setInput(face_blob)
    vec = embedder.forward()
    return vec.flatten()

def verificar_autorizacao(emb_novo, embeddings_autorizados, nomes_autorizados, threshold=0.6):
    if len(embeddings_autorizados) == 0:
        return False, None, None

    distancias = []

    for e in embeddings_autorizados:
        if emb_novo.shape != e.shape:
            continue
        dist = np.linalg.norm(emb_novo - e)
        distancias.append(dist)

    if len(distancias) == 0:
        return False, None, None

    min_idx = np.argmin(distancias)

    if distancias[min_idx] <= threshold:
        return True, nomes_autorizados[min_idx], distancias[min_idx]
    else:
        return False, None, None

def capturar_rosto():
    cap = cv2.VideoCapture(0)
    rosto_capturado = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            rosto_capturado = frame[y:y+h, x:x+w]
            cv2.imshow("Rosto", rosto_capturado)
            break

        tecla = cv2.waitKey(1) & 0xFF

        if rosto_capturado is not None and tecla == ord('c'):
            break
        if tecla == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    return rosto_capturado

# =======================
# EXECUÇÃO
# =======================
novo_rosto = capturar_rosto()

if novo_rosto is not None:
    emb_novo = gerar_embedding(novo_rosto)

    autorizado, nome, dist = verificar_autorizacao(
        emb_novo, embeddings_aut, nomes_aut
    )

    if autorizado:
        print(f"Acesso permitido para {nome} (distância: {dist:.4f})")
    else:
        print("Acesso negado! Rosto não reconhecido.")
else:
    print("Nenhum rosto capturado!")