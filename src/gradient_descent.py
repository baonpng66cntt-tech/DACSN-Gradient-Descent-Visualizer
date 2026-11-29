import numpy as np


def grad(x):
    return 2*x + 5*np.cos(x)


def cost(x):
    return x**2 + 5*np.sin(x)


def myGD1(eta, x0):
    x = [x0]
    for it in range(100):
        x_new = x[-1] - eta*grad(x[-1])
        x.append(x_new)
        if abs(grad(x_new)) < 1e-3:
            break
    return (x, it + 1)