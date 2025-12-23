from re import A
import numpy as np
import libreria as lib

def main():
    #print("=== Resolver sistema lineal aleatorio usando descomposición QR ===\n")

     # Datos ingresados por el usuario
    m = 4 # Número de filas de A 
    n = 4 # Número de columnas de A
    min_val = 0 # Valor mínimo aleatorio
    max_val = 9 # Valor máximo aleatorio

    # Generar sistema aleatorio
    A, b = generar_sistema_aleatorio(m, n, min_val, max_val)

    print("\nMatriz A generada:")
    print(A)
    print("\nVector b generado:")
    print(b)

    # Resolver usando QR (función de tu librería)
    x, info = qr_solve_general(A, b)

    print("\n=== Resultado ===")
    print("Tipo de sistema:", info["tipo"])
    print("Rango de A:", info["rango"])
    print("\nSolución x:")
    print(x)

if __name__ == "__main__":
    main()