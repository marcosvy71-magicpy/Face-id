import mysql.connector

def conectar():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="autorizadosbd",
        port=3307
    )

# teste
try:
    conn = conectar()
    print("Conectou 🔥")
    conn.close()
except Exception as e:
    print("Erro:", e)