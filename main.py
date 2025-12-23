import numpy as np
import libreria as lib
import time


n= 3 #Tamaño de sitema lineal
A= np.random.rand(n,n)
#A[0,0]=0
b=np.random.rand(n,1)
#print(A)
#print(b)

star_time=time.perf_counter()
sol=lib.GaussElimSimple(A,b)
end_time=time.perf_counter()
elapsed_time=end_time-star_time
print("tiempo transcurrido en segundos  : ",elapsed_time)
#print(sol)
residuo=A@sol-b
#print(residuo)
print("Norma del residuo:",np.linalg.norm(residuo))


    