import numpy as np


class Sequentiel(object):
    """
    Classe Sequentiel, permettant de mettre en séquence des modules et ainsi de créer un réseau.
    """

    def __init__(self: object, modules: list[object]) -> None:
        """
        Initialisation du réseau.
        """

        self.modules = modules

        for i in range(len(self.modules) - 1):
            gauche, droite = self.modules[i: i+2]
            gauche.next, droite.previous = droite, gauche

        return
    

    def inference(self: object, input: np.ndarray) -> np.ndarray[float]:
        """
        Centralisation des forwards de chaque module du réseau.
        """

        for m in self.modules:
            input = m.forward(input)

        return input
    
    
    def prediction(self: object, input: np.ndarray) -> np.ndarray[int]:
        """
        Centralisation des forwards de chaque module du réseau.

        Et prédit la classe de la sortie.
        """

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