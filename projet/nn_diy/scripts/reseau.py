import numpy as np
from scripts.module import Module


class Sequentiel(object):
    """
    Classe représentant un modèle séquentiel de modules.

    Permet de chaîner plusieurs modules dans un ordre défini afin de construire un réseau de neurones
    où les sorties d'un module servent d'entrée au suivant.
    """

    def __init__(self: object, modules: list) -> None:
        """
        Initialisation de Sequentiel.

        Parameters
        ----------
        modules : list
            Liste d'objet d'instance de la classe Module, permettant donc un réseau (succesion de module).

        Returns
        -------
        None
        """
        assert isinstance(modules, list), "Les modules doivent être données sous forme de liste."
        assert len(modules) > 0, "Un réseau doit être constitué d'au moins un module."

        self.modules = modules

        for i in range(len(self.modules) - 1):
            gauche, droite = self.modules[i: i+2]
            gauche.next, droite.previous = droite, gauche

        return
    

    def inference(self: object, input: np.ndarray) -> np.ndarray:
        """
        Lance le forward tout le long du réseau.

        Parameters
        ----------
        input : np.ndarray
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Array contenant la sortie du forward.
        """
        assert isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."

        for m in self.modules:
            input = m.forward(input)

        return input
    
    
    def prediction(self: object, input: np.ndarray) -> np.ndarray:
        """
        Lance le forward tout le long du réseau et associe un label au forward.

        Parameters
        ----------
        input : np.ndarray
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Array contenant les labels de la sortie du forward.
        """
        assert isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."

        last = self.modules[-1].__class__.__name__

        if last == "Tanh":
            return np.sign(self.inference(input))
        
        elif last == "Sigmoide":
            return np.where(self.inference(input) <= 0.5, 0, 1)
        
        elif last == "Softmax" or last == "LogSoftmax":
            return np.argmax(self.inference(input), axis=-1)[:, np.newaxis]

        elif last == "branches_Softmax":
            pred = self.inference(input)
            branches = self.modules[-1].branches

            if pred.ndim == 2:
                pred = np.expand_dims(pred, axis=0)
            
            batch, exemple, dim = pred.shape
    
    
            bloc_size = dim // branches
            pred_reshaped = pred.reshape(batch, exemple, branches, bloc_size)
    
            return np.argmax(pred_reshaped, axis=-1)