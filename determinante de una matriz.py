import numpy as np
import libreria as lib

if __name__ == "__main__":
    n = 3
    A = lib.matriz_aleatoria(n, 1, 10)
    
    print("\nMatriz generada aleatoriamente:")
    print(A)
    
    detA = lib.determinante_elemental(A)
    print(f"\nDeterminante calculado por operaciones elementales: {detA:.4f}")