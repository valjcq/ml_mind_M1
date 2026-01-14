import numpy as np

class Loss(object):
    """
    Classe Loss qui se branche à la fin du réseau.
    """

    def __init__(self, nom: str, Y: np.ndarray) -> None:
        """
        Initialisation de la Loss et de la supervision.
        """

        self.nom = nom
        self.Y = Y

        return


    def compute_gradient(self: object) -> None:
        """
        Calcul du gradient.
        """

        return

    def back_propagation(self) -> None:
        """
        Initialise la back-propagation.
        """

        self.compute_gradient()
        if self.previous is not None:
            self.previous.back_propagation()
        
        return
    

class MSE(Loss):
    """
    Classe de la fonction de coût MSE.
    """

    def __init__(self: object, Y: np.ndarray, nom: str = "MSE", next: object = None, previous: object = None, input: np.ndarray = None) -> None:
        """
        Initialise la MSE et sa supervision.
        """

        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input
        
        return

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul de la MSE.
        """

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return (1 / len(Y[0])) * np.sum((input - Y)**2, axis=-1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, pour la MSE, revient à un vecteur.
        """

        self._gradient_out_in = (-2 / len(self.Y[0])) * (self.Y - self.input)
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return


class BCE(Loss):
    """
    Classe de la fonction de coût BCE.
    """

    def __init__(self: object, Y: np.ndarray, nom: str = "BCE", next: object = None, previous: object = None, input: np.ndarray = None) -> None:
        """
        Initialise la BCE et sa supervision.
        """

        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul de la BCE.
        """

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return np.sum(-Y*np.log(input) - (1 - Y)*np.log(1 - input), axis=-1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, pour la BCE.
        """

        self._gradient_out_in = -self.Y/self.input + (1- self.Y)/(1 - self.input)
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return
    

class CE(Loss):
    """
    Classe de la fonction de coût CE, sans implémentation du Softmax.

    Ainsi le Softmax doit être explicite dans le réseau.
    """

    def __init__(self: object, Y: np.ndarray, nom: str = "CE", next: object = None, previous: object = None, input: np.ndarray = None) -> None:
        """
        Initialise la CE et sa supervision.
        """

        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input

        return

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul de la CE.
        """

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return np.sum(-Y*np.log(input), axis=-1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, pour la CE.
        """

        self._gradient_out_in = -self.Y/(self.input + 1e-3)
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return


class LogCE(Loss):
    """
    Classe de la fonction de coût LogCE, sans implémentation du LogSoftmax.

    Ainsi le LogSoftmax doit être explicite dans le réseau.
    """
    def __init__(self: object, Y: np.ndarray, nom: str = "LogCE", next: object = None, previous: object = None, input: np.ndarray = None) -> None:
        """
        Initialise la LogCE et sa supervision.
        """

        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul du la LogCE.
        """

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return np.sum(-Y*input, axis=1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, pour la LogCE.
        """

        self._gradient_out_in = -self.Y
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return