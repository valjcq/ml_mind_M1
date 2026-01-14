import numpy as np
from scripts.reseau import Sequentiel
from scripts.loss import Loss


class Optim(object):
    """
    Optimiseur personnalisé pour l'entraînement de réseaux de neurones.

    Cette classe facilite l'entraînement en encapsulant les opérations liées à la mise à jour des paramètres,
    à la gestion des modules (précédent/suivant) et à la définition de la fonction de perte.
    """


    def __init__(self: object, reseau: Sequentiel, loss: Loss, eps: float, SEED: int = 12) -> None:
        """
        Initialisation de l'optimiseur.

        Parameters
        ----------
        reseau : Sequentiel
            Instance de la classe Sequentiel, étant donc un réseau (succesion de module).

        loss : Loss
            Instance de la classe Loss, étant donc une loss (fonction à optimiser).    

        eps:  float
            Pas de descente de gradient.
        
        SEED : int = 12
            Seed permettant la reproductibilité.

        Returns
        -------
        None
        """
        assert isinstance(eps, int) or isinstance(eps, float), "Le pas doit être numérique."
        assert isinstance(SEED, int) or isinstance(SEED, float), "La seed doit être numérique."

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
        Charge un batch dans le réseau, en parcourant les forwards de chaque module.

        Parameters
        ----------
        input : np.ndarray
            Array contenant l'entrée du réseau.
        
        Y : np.ndarray
            Supervision du réseau.

        Returns
        -------
        None
        """
        assert isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."
        assert isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."

        self.M[0].input = input
        self.M[0].taille_batch = input.shape[0]

        self.M[-1].Y = Y

        for i in range(len(self.M) - 1):
            gauche, droite = self.M[i: i+2]
            output = gauche.forward()
            droite.input = output
            droite.taille_batch = output.shape[0]

        return
    

    def optimisation(self: object) -> None:
        """
        Lance le calcul des gradients et des deltas, puis mets à jour les paramètres avec un learning rate.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.M[-1].back_propagation()

        for m in self.LINEARS:
            m.update_parameters(gradient_step=self.lr)

        return
    

    def perte(self: object, input: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Calcul la valeur de la perte pour un input donné.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        assert isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."
        assert isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."

        return self.M[-1].forward(self.reseau.inference(input), Y)