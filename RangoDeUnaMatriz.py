import numpy as np
import libreria as lib

if __name__ == "__main__":
    # Parámetros de la matriz aleatoria
    #m = 4 # Número de filas
    #n = 5 # Número de columnas
    #min_val = 0 # Valor mínimo aleatorio
    #max_val = 9 # Valor máximo aleatorio

    # Generar matriz aleatoria
    #A = np.random.randint(min_val, max_val + 1, size=(m, n)).astype(float)

    #print("\nMatriz generada A:")
    #print(A)

    A=np.random.rand(5,5)
    print(A)

    # Calcular rango
    r = lib.rango_matriz(A)

    print("\nEl rango de A es:", r)
    print("\nEl rango de A  por numpy es:", np.linalg.matrix_rank(A))