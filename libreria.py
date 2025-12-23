import numpy as np
from numpy.linalg import matrix_rank, pinv, norm

def intercambiaFilas (A, fil_i, fil_j):
    A[[fil_i,fil_j],:]=A[[fil_j,fil_i],:]

def operacionFila(A,fil_m,fil_piv,factor):
    A[fil_m,:]=A[fil_m,:]-factor*A[fil_piv,:]

def reescalaFila(A,fil_m,factor):
    A[fil_m,:]=factor*A[fil_m,:]

def escalonasimple(A):
    nfil=A.shape[0]
    ncol=A.shape[1]

    for j in range(0,nfil):
        for i in range(j+1, nfil):
         ratio=A[i,j]/A[j,j]
         operacionFila(A,i,j,ratio)

def escalonaConPiv(A):
    nfil=A.shape[0]
    ncol=A.shape[1]

    for j in range(0,nfil):
        imax=np.argmax(np.abs(A[j:nfil,j]))
        intercambiaFilas(A,j+imax,j)
        for i in range(j+1,nfil):
            ratio=A[i,j]/A[j,j]
            operacionFila(A,i,j,ratio)

def sustRegresiva(A,b): #Resuelve un sistema escalonado
    N=b.shape[0]  # A y b deben ser array numpy bidimensional
    x=np. zeros((N,1))
    for i in range(N-1,-1,-1):
        x[i,0]=(b[i,0]-np.dot(A[i,i+1:N],x[i+1:N,0]))/A[i,i]
    return x # Array bidimensional

def sustProgresiva(A,b): #Resuelve un sistema escalonado y A es triangular superior
    N=b.shape[0]  # A y b deben ser array numpy bidimensional
    x=np. zeros((N,1))
    for i in range(0,N):
        x[i,0]=(b[i,0]-np.dot(A[i,0:i],x[0:i,0]))/A[i,i]
    return x # Array bidimensional
                
def GaussElimSimple(A,b):
    Ab=np.append(A,b,axis=1)
    escalonasimple(Ab)
    #print(Ab)
    A1=Ab[:,0:Ab.shape[1]-1].copy()
    b1=Ab[:,Ab.shape[1]-1].copy()
    b1=b1.reshape(b.shape[0],1)
    x=sustRegresiva(A1,b1)
    return x # Array bidimensional

def GaussElimComPiv(A,b):
    Ab=np.append(A,b,axis=1)
    escalonaConPiv(Ab)
    #print(Ab)
    A1=Ab[:,0:Ab.shape[1]-1].copy()
    b1=Ab[:,Ab.shape[1]-1].copy()
    b1=b1.reshape(b.shape[0],1)
    x=sustRegresiva(A1,b1)
    return x # Array bidimensional

def hilbert_matrix(n):
    A=np.zeros((n,n))
    for i in range(1,n+1):
        for j in range(1,n+1):
            A[i-1,j-1]=1/(i+j-1)
    return A

def LUdescomposicion(A):   # A debe ser una matriz cuadrada
    nrows=A.shape[0]     #Numero de filas
    U=A.copy()
    L=np.eye(nrows,nrows, dtype=np.float64)

    for col in range(0,nrows-1):
        for row in range(col+1,nrows):
            mult= U[row,col]/U[col,col] #multiplicador
            L[row,col]=mult
            operacionFila(U,row,col,mult)

    return(L,U)

def SolveBYLU(A,b):
    LU=LUdescomposicion(A)
    L=LU[0]
    U=LU[1]

    Y=sustProgresiva(L,b)
    X=sustRegresiva(U,Y)

    return X

import numpy as np
from libreria import GaussElimComPiv  # o GaussElimSimple si no quieres pivoteo

def matriz_inversa(A):
    """Calcula la matriz inversa de A resolviendo A·x = e_i para cada columna e_i de la identidad."""
    if A.shape[0] != A.shape[1]:
        raise ValueError("La matriz A debe ser cuadrada.")
    A = A.astype(float)
    n = A.shape[0]
    I = np.eye(n)
    A_inv = np.zeros_like(A, dtype=float)

    # Resolver A·x_i = e_i para cada columna de la identidad
    for i in range(n):
        e_i = I[:, [i]]
        x_i = GaussElimComPiv(A.copy(), e_i)
        A_inv[:, i] = x_i.flatten()
    return A_inv


def matriz_aleatoria(n, min_val=1, max_val=10):
    """Genera una matriz aleatoria n×n con valores entre min_val y max_val."""
    A = np.random.randint(min_val, max_val, size=(n, n)).astype(float)
    return A


def rango_matriz(A, tol=1e-12):
    """
    Calcula el rango de una matriz A usando eliminación Gaussiana con pivoteo.
    """
    A = A.astype(float).copy()   # copiamos para no modificar la matriz original
    filas, columnas = A.shape

    # Escalonamiento
    escalonaConPiv(A)

    # Contar filas no nulas
    rango = 0
    for i in range(filas):
        if np.any(np.abs(A[i, :]) > tol):
            rango += 1

    return rango


def determinante_elemental(A):
    """
    Calcula el determinante de una matriz cuadrada A
    usando operaciones elementales (eliminación Gaussiana).
    """
    if A.shape[0] != A.shape[1]:
        raise ValueError("La matriz debe ser cuadrada.")

    A = A.astype(float).copy()
    n = A.shape[0]
    det = 1
    signo = 1  # Para contar los cambios de fila

    for j in range(n):
        # Buscar pivote (si el pivote actual es 0, intercambiar filas)
        if A[j, j] == 0:
            for k in range(j+1, n):
                if A[k, j] != 0:
                    intercambiaFilas(A, j, k)
                    signo *= -1  # cada intercambio cambia el signo del determinante
                    break
            else:
                # Si toda la columna es cero, determinante = 0
                return 0
        
        pivote = A[j, j]
        det *= pivote
        
        # Escalar fila para tener pivote = 1 (no necesario para el det, pero más limpio)
        # A[j, :] = A[j, :] / pivote  # opcional, no afecta el resultado
        
        # Eliminar debajo del pivote
        for i in range(j+1, n):
            factor = A[i, j] / pivote
            operacionFila(A, i, j, factor)
    
    return signo * det
    
    L, U = LUdescomposicion(A.copy())
    detU = np.prod(np.diag(U))  # producto de los elementos diagonales de U
    return detU

def gram_schmidt_general(A, tol=1e-12):
    """
    Ortonormalización de Gram-Schmidt (clásico) para cualquier A (m x n).
    Devuelve Q (m x n) cuyas columnas son ortonormales cuando sea posible.
    Si una columna es linealmente dependiente, su columna en Q será el vector cero.
    """
    A = A.astype(float)
    m, n = A.shape
    Q = np.zeros((m, n), dtype=float)

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            # usar producto interno entre q_i y a_j
            coeff = np.dot(Q[:, i], A[:, j])
            v -= coeff * Q[:, i]
        norma = np.linalg.norm(v)
        if norma <= tol:
            # columna linealmente dependiente (o numéricamente cercana)
            Q[:, j] = np.zeros(m)
        else:
            Q[:, j] = v / norma
    return Q

def QR_gram_schmidt_general(A, tol=1e-12):
     A = np.array(A, dtype=float)
     m, n = A.shape
     r = min(m, n)

     Q = np.zeros((m, r))
     R = np.zeros((r, n))
     V = A.copy()

     for i in range(r):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] < tol:
            Q[:, i] = 0
        else:
            Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]

     return Q, R

def qr_solve_general(A, b, tol=1e-12):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).reshape(-1, 1)
    m, n = A.shape

    info = {"m": m, "n": n, "rango": matrix_rank(A), "tipo": None}

    # Caso 1: sistema cuadrado
    if m == n:
        Q, R = QR_gram_schmidt_general(A)
        y = Q.T @ b
        x = sustRegresiva(R, y)
        info["tipo"] = "Cuadrado"
        return x, info

    # Caso 2: sistema sobredeterminado (m > n)
    elif m > n:
        Q, R = QR_gram_schmidt_general(A)
        Q1 = Q[:, :n]
        R1 = R[:n, :]
        y = Q1.T @ b
        try:
            x = sustRegresiva(R1, y)
            info["tipo"] = "Sobredeterminado (mínimos cuadrados)"
        except np.linalg.LinAlgError:
            x = pinv(A) @ b
            info["tipo"] = "Sobredeterminado (rango deficiente - pseudoinversa)"
        return x, info

    # Caso 3: sistema subdeterminado (m < n)
    else:
        # Solución de norma mínima usando QR de Aᵀ
        Q, R = QR_gram_schmidt_general(A.T)
        y = Q.T @ b
        try:
            x_temp = np.linalg.solve(R.T, y)
            x = Q @ x_temp
            info["tipo"] = "Subdeterminado (norma mínima)"
        except np.linalg.LinAlgError:
            x = pinv(A) @ b
            info["tipo"] = "Subdeterminado (rango deficiente - pseudoinversa)"
        return x, info

def generar_sistema_aleatorio(m, n, min_val=-10, max_val=10):
    """
    Genera un sistema lineal aleatorio A·x = b,
    con A de tamaño m×n y b un vector columna de tamaño m.
    """
    A = np.random.randint(min_val, max_val + 1, size=(m, n)).astype(float)
    b = np.random.randint(min_val, max_val + 1, size=(m, 1)).astype(float)
    return A, b
