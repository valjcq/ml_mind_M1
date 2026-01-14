import numpy as np
import sys
import matplotlib.pyplot as plt

from mltools import plot_data, plot_frontiere, make_grid, gen_arti


def mse(w, x, y):
    """
    Mean Squared Error (MSE)
    :param w: Weight vector (shape: [features, 1])
    :param x: Data matrix (shape: [samples, features])
    :param y: Target values (shape: [samples, 1])
    :return: Mean Squared Error (scalar)
    """
    A = np.dot(x, w) - y  # Compute prediction errors
    return (A.T @ A) / x.shape[0]  # Mean of squared errors



def mse_grad(w, x, y):
    """
    Gradient of the Mean Squared Error (MSE)
    :param w: Weight vector (shape: [features, 1])
    :param x: Data matrix (shape: [samples, features])
    :param y: Target values (shape: [samples, 1])
    :return: Gradient of the Mean Squared Error (shape: [features, 1])
    """
    return 2 * x.T @ (x @ w - y) / x.shape[0]  # Compute the gradient of the MSE


def reglog(w, x, y):
    """
    Loglikelihood de la régression logistique
    :param w: vecteur de poids
    :param x: données
    :param y: labels
    """
    return np.sum(np.log(1 + np.exp(-y * np.matmul(x, w)))) / x.shape[0]


def reglog_grad(w, x, y):
    """
    Gradient de la loglikelihood de la régression logistique
    :param w: vecteur de poids
    :param x: données
    :param y: labels
    :return: Gradient de la loglikelihood (shape: [features, 1])
    """
    a = -np.sum(y * x / (1 + np.exp(y * np.matmul(x, w))), axis=0).reshape(-1, 1) / x.shape[0]
    print(f"reglog_grad: {a}")
    return a


def descente_gradient(datax, datay, f_loss, f_grad, eps, iter, verbose=False, cout = False):
    """
    Compute the gradient descent for a given loss function and gradient
    :param datax: data matrix
    :param datay: target values
    :param f_loss: loss function
    :param f_grad: gradient function
    :param eps: learning rate
    :param iter: number of iterations
    """
    if cout:
        lcout = []
    w = np.random.randn(datax.shape[1], 1)  # Initialize the weight vector
    for i in range(iter):
        w = w - eps * f_grad(w, datax, datay)  # Update the weight vector
        if verbose and iter % 10 == 0:
            plot_frontiere(datax, lambda x: np.sign(x.dot(w)), step=100)
            plot_data(datax, datay)
            plt.show()
        if cout:
            lcout.append(float(f_loss(w, datax, datay)))
    if cout:
        return w, lcout
    else:
        return w


def check_fonctions():
    # On fixe la seed de l'aléatoire pour vérifier les fonctions
    np.random.seed(0)
    datax, datay = gen_arti(epsilon=0.1)
    wrandom = np.random.randn(datax.shape[1],1)
    data_mse = mse(wrandom, datax, datay)
    data_reglog = reglog(wrandom, datax, datay)
    data_mse_grad = mse_grad(wrandom, datax, datay)
    data_reglog_grad = reglog_grad(wrandom, datax, datay)
    assert (np.isclose(mse(wrandom, datax, datay).mean(), 0.54731, rtol=1e-4))
    assert (np.isclose(reglog(wrandom, datax, datay).mean(), 0.57053, rtol=1e-4))
    assert (np.isclose(mse_grad(wrandom, datax, datay).mean(), -1.43120, rtol=1e-4))
    assert (np.isclose(reglog_grad(wrandom, datax, datay).mean(), -0.42714, rtol=1e-4))
    np.random.seed()


if __name__ == "__main__":
    # Tirage d'un jeu de données aléatoire avec un bruit de 0.1
    datax, datay = gen_arti(nbex=1000, data_type=0, epsilon=0.1)
    # Fabrication d'une grille de discrétisation pour la visualisation de la fonction de coût
    grid, x_grid, y_grid = make_grid(xmin=-2, xmax=2, ymin=-2, ymax=2, step = 100)
    # Vérification des fonctions
    check_fonctions()
    # Visualisation des données
    plt.figure()
    # Visualisation des données et de la frontière de décision pour un vecteur de poids w
    w, lcout1 = descente_gradient(datax, datay, mse, mse_grad, 0.01, 1000, False, True)
    w, lcout2 = descente_gradient(datax, datay, mse, mse_grad, 0.01, 1000, False, True)
    w, lcout3 = descente_gradient(datax, datay, mse, mse_grad, 0.01, 1000, False, True)
    w, lcout4 = descente_gradient(datax, datay, mse, mse_grad, 0.01, 1000, False, True)
    print(f"w = {w}")
    plt.plot(np.arange(0, 1000, 1), lcout1)
    plt.plot(np.arange(0, 1000, 1), lcout4, color='blue')
    plt.plot(np.arange(0, 1000, 1), lcout3, color= 'red')
    plt.plot(np.arange(0, 1000, 1), lcout2, color='pink')
    plt.title("Evolution du cout en fonction du nombre d'iter")
    plt.show()

    w , lcout1 = descente_gradient(datax, datay, reglog, reglog_grad, 0.01, 1000, False, True)
    w , lcout2 = descente_gradient(datax, datay, reglog, reglog_grad, 0.01, 1000, False, True)
    w , lcout3 = descente_gradient(datax, datay, reglog, reglog_grad, 0.01, 1000, False, True)
    w , lcout4 = descente_gradient(datax, datay, reglog, reglog_grad, 0.01, 1000, False, True)
    print(f"w log: {w}")
    plt.plot(np.arange(0, 1000, 1), lcout1)
    plt.plot(np.arange(0, 1000, 1), lcout4, color='blue')
    plt.plot(np.arange(0, 1000, 1), lcout3, color= 'red')
    plt.plot(np.arange(0, 1000, 1), lcout2, color='pink')
    plt.title("Evolution du cout en fonction du nombre d'iter")
    plt.show()
    datax, datay = gen_arti(nbex=1000, data_type=1, epsilon=0.1)
    lcout = []
    for learning_rate in [0.01, 0.1, 0.3, 0.6]:
        w, cout = descente_gradient(datax, datay, mse, mse_grad, learning_rate, 1000, verbose=False, cout=True)
        lcout.append(cout)
        plt.plot(np.arange(0, 1000, 1), cout, label=f"learning rate = {learning_rate}")
    print(f'lcout: {lcout}')
    plt.legend()
    plt.title("Evolution du cout en fonction du nombre d'iter")
    plt.show()        
    # Visualisation de la frontière de décision
    plt.figure()
    plot_frontiere(datax, lambda x: np.sign(x.dot(w)), step=100)
    plot_data(datax, datay)
    plt.show()
    # Visualisation de la fonction de coût
    plt.figure()
    plt.contourf(x_grid, y_grid, mse(w, grid, np.zeros(grid.shape[0])), 100)
    plt.colorbar()
    plt.show()