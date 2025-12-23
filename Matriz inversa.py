import numpy as np
import libreria as lib

if __name__ == "__main__":
    n = 3
    A = lib.matriz_aleatoria(n)
    print("\nMatriz generada aleatoriamente A:")
    print(A)

    # Calcular su inversa
    try:
        A_inv = lib.matriz_inversa(A)
        print("\nMatriz inversa de A:")
        print(A_inv)

        # Verificación
        print("\nComprobación (A * A_inv):")
        print(np.dot(A, A_inv))
        print("\nSi la matriz es correctamente invertible, este resultado debe aproximarse a la identidad.")
    except Exception as e:
        print("\nError:", e)