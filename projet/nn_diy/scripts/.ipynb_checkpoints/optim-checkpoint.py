import numpy as np


class Optim(object):
    """
    Classe Optimiseur, permet de faciliter l'apprentissage d'un reseau.
    """

    def __init__(self: object, reseau: object, loss: object, eps: float, SEED: int = 12) -> None:
        """
        Initialisation de l'optimiseur.
        """

        np.random.seed(SEED)
        self.reseau = reseau

        if type(self.reseau.modules[-1]).__bases__[0].__name__ == "Loss":
            self.M = self.reseau.modules[:-1] + [loss]
        else:
            self.M = self.reseau.modules + [loss]

        self.LINEARS = [m for m in self.M if m.__class__.__name__ in ["Lineaire", "partage_Lineaire", "non_partage_Lineaire"]]

        self.M[-2].next, self.M[-1].previous = loss, self.M[-2]

        self.loss = loss
        self.lr = eps

        return
    

    def chargement(self: object, input: np.ndarray, Y: np.ndarray) -> None:
        """
        Chargement d'un batch dans tout le réseau.
        """

        self.M[0].input = input
        self.M[0].taille_batch = input.shape[0]

        self.M[-1].Y = Y

        for i in range(len(self.M) - 1):
            gauche, droite = self.M[i: i+2]
            output = gauche.forward()
            droite.input = output
            droite.taille_batch = output.shape[0]

        return
    

    def optimisation(self: object):
        """
        Calcul des gradients et mise à jour des paramètres avec un learning rate.
        """
        self.M[-1].back_propagation()

        for m in self.LINEARS:
            m.update_parameters(gradient_step=self.lr)

        return
    

    def perte(self: object, input: np.ndarray, Y: np.ndarray):
        """
        Calcul la valeur de la perte pour un input donné.
        """

        return self.M[-1].forward(self.reseau.inference(input), Y)