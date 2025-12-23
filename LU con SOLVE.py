import numpy as np
import libreria as lib
n=40
A=np.random.rand(n,n)
b=np.random.rand(n,1)
x=lib.SolveBYLU(A,b)
print("||Ax-b||_1:\n", np.linalg.norm(A@x-b,1))