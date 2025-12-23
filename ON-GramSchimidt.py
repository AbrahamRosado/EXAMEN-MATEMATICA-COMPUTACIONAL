import numpy as np
import libreria as lib

if __name__ == "__main__":
    print("Gram–Schmidt para cualquier matriz aleatoria m x n")
    m =4 #Ingrese número de filas
    n =4 #Ingrese número de columnas

    # Generar cualquier matriz aleatoria entera en [min_val, max_val)
    min_val = 1 #Valor mínimo entero (por defecto 1)
    max_val = 10 #Valor máximo entero exclusivo (por defecto 10)

    A = np.random.randint(min_val, max_val, size=(m, n)).astype(float)
    print("\nMatriz A:")
    print(A)

    Q = lib.gram_schmidt_general(A)
    print("\nMatriz Q (ortonormalización):")
    print(Q)

    print("\nComprobación Q^T Q:")
    print(np.round(Q.T @ Q, 6))