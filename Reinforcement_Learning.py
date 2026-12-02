#Practical 6- Reinforcement Learning
import numpy as np
import random

q = np.zeros((3,3,4))
a = [(-1,0),(1,0),(0,-1),(0,1)]

for e in range(200):
    s = (0,0)
    while s != (2,2):
        k = random.randrange(4) if random.random()<0.2 else np.argmax(q[s])
        n = tuple(np.array(s)+a[k])
        if not all(0<=i<3 for i in n) or n==(1,1):
            n = s
        r = 10 if n==(2,2) else -1
        q[s][k] += 0.1*(r+0.9*np.max(q[n])-q[s][k])
        s = n

print(np.array(['U','D','L','R'])[q.argmax(axis=2)])
