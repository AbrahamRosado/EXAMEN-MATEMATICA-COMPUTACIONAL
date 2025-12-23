import numpy as np
import libreria as lib

if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    print("=== DESCOMPOSICIÓN QR USANDO GRAM–SCHMIDT ===\n")

    # Ingresar tamaño de la matriz
    m =6 #Ingrese el número de filas de la matriz A
    n =5 #Ingrese el número de columnas de la matriz A: 

    # Crear matriz aleatoria
    A = np.random.randn(m, n)

    print("\nMatriz A generada aleatoriamente:")
    print(A)

    # Calcular Q y R
    Q, R = lib.QR_gram_schmidt_general(A)

    # Mostrar resultados
    print("\nMatriz Q (ortonormal):")
    print(Q)

    print("\nMatriz R (triangular superior):")
    print(R)

    # Comprobación de ortogonalidad y recomposición
    print("\nVerificación Q^T Q ≈ I:")
    print(np.dot(Q.T, Q))

    print("\nVerificación de la recomposición A ≈ Q @ R:")
    print(np.allclose(A, Q @ R, atol=1e-8))

    print("\nError de reconstrucción (||A - QR||):", np.linalg.norm(A - Q @ R))