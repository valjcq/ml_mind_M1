import numpy as np
from scripts.module import Module


class Loss(object):
    """
    Classe Loss permettant de dirigier l'objectif du réseau, se branche à la fin du réseau.
    """


    def __init__(self: object, nom: str, Y: np.ndarray) -> None:
        """
        Initialisation de la Loss.

        Parameters
        ----------
        nom : str
            Nom de la Loss.
        
        Y : np.ndarray
            Supervision de la sortie de la Loss.

        Returns
        -------
        None
        """
        assert isinstance(Y, np.ndarray), "La supervision doit être un Array."
        assert isinstance(nom, str), "Le nom de la Loss doit être un string."

        self.nom = nom
        self.Y = Y

        return
    
    
    def compute_gradient(self: object) -> None:
        """
        Squelette de la fonction de calcul des gradients.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        return None
    

    def back_propagation(self: object) -> None:
        """
        Fonction permettant le calcul de la back-propagation.
        Calcul les gradients du module, et lance la même fonction sur le module précédant.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.compute_gradient()
        if self.previous is not None:
            self.previous.back_propagation()
        
        return
    


class MSE(Loss):
    """
    Classe de la fonction de coût MSE, hérite de la classe Loss.
    """


    def __init__(self: object, Y: np.ndarray, nom: str = "MSE", next: Module = None, previous: Module = None, input: np.ndarray = None) -> None:
        """
        Initialisation de la MSE.

        Parameters
        ----------
        Y : np.ndarray
            Supervision de la sortie de la MSE.

        nom : str = "MSE"
            Nom de la Loss.    

        next:  object = None
            Le module suivant la MSE.
        
        previous : object = None
            Le module précédant la MSE.

        input : np.ndarray = None
            Entrée du module.

        Returns
        -------
        None
        """
        assert isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert isinstance(nom, str), "Le nom de la Loss doit être une chaîne de caractères (str)."
        assert next is None or isinstance(next, Module), "Le module suivant (next) doit être un Module ou None."
        assert previous is None or isinstance(previous, Module), "Le module précédant (previous) doit être un Module ou None."
        assert isinstance(input, np.ndarray) or input is None, "L'entrée doit être un np.ndarray."

        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input
        
        return
    

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray:
        """
        Forward de la MSE, calcule (y - ŷ)².

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.
        
        Y : np.ndarray = None
            Supervision de la sortie de la MSE.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        assert Y is None or isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert input is None or isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return (1 / len(Y[0])) * np.sum((input - Y)**2, axis=-1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Fonction permettant le calcul du gradient des sorties par rapport aux entrées du module.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        self._gradient_out_in = (-2 / len(self.Y[0])) * (self.Y - self.input)
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return



class BCE(Loss):
    """
    Classe de la fonction de coût BCE, hérite de la classe Loss.
    """


    def __init__(self: object, Y: np.ndarray, nom: str = "BCE", next: Module = None, previous: Module = None, input: np.ndarray = None) -> None:
        """
        Initialisation de la BCE.

        Parameters
        ----------
        Y : np.ndarray
            Supervision de la sortie de la BCE.

        nom : str = "BCE"
            Nom de la Loss.    

        next:  object = None
            Le module suivant la BCE.
        
        previous : object = None
            Le module précédant la BCE.

        input : np.ndarray = None
            Entrée du module.

        Returns
        -------
        None
        """
        assert isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert isinstance(nom, str), "Le nom de la Loss doit être une chaîne de caractères (str)."
        assert next is None or isinstance(next, Module), "Le module suivant (next) doit être un Module ou None."
        assert previous is None or isinstance(previous, Module), "Le module précédant (previous) doit être un Module ou None."
        assert isinstance(input, np.ndarray) or input is None, "L'entrée doit être un np.ndarray."

        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray:
        """
        Forward de la BCE, calcule -y*log(ŷ) - (1 - y)*log(1 - ŷ).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.
        
        Y : np.ndarray = None
            Supervision de la sortie de la BCE.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        assert Y is None or isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert input is None or isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return np.sum(-Y*np.log(input) - (1 - Y)*np.log(1 - input), axis=-1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Fonction permettant le calcul du gradient des sorties par rapport aux entrées du module.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        self._gradient_out_in = -self.Y/self.input + (1- self.Y)/(1 - self.input)
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return
    


class CE(Loss):
    """
    Classe de la fonction de coût CE, hérite de la classe Loss, sans implémentation du Softmax.

    Ainsi le Softmax doit être explicite dans le réseau.
    """


    def __init__(self: object, Y: np.ndarray, nom: str = "CE", next: Module = None, previous: Module = None, input: np.ndarray = None) -> None:
        """
        Initialisation de la CE.

        Parameters
        ----------
        Y : np.ndarray
            Supervision de la sortie de la CE.

        nom : str = "CE"
            Nom de la Loss.    

        next:  object = None
            Le module suivant la CE.
        
        previous : object = None
            Le module précédant la CE.

        input : np.ndarray = None
            Entrée du module.

        Returns
        -------
        None
        """
        assert isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert isinstance(nom, str), "Le nom de la Loss doit être une chaîne de caractères (str)."
        assert next is None or isinstance(next, Module), "Le module suivant (next) doit être un Module ou None."
        assert previous is None or isinstance(previous, Module), "Le module précédant (previous) doit être un Module ou None."
        assert isinstance(input, np.ndarray) or input is None, "L'entrée doit être un np.ndarray."


        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray:
        """
        Forward de la CE, calcule somme{i: -y_i*log(ŷ_i)}.

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.
        
        Y : np.ndarray = None
            Supervision de la sortie de la CE.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        assert Y is None or isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert input is None or isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return np.sum(-Y*np.log(input), axis=-1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Fonction permettant le calcul du gradient des sorties par rapport aux entrées du module.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        self._gradient_out_in = -self.Y/self.input
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return



class LogCE(Loss):
    """
    Classe de la fonction de coût LogCE, hérite de la classe Loss, sans implémentation du LogSoftmax.

    Ainsi le LogSoftmax doit être explicite dans le réseau.
    """


    def __init__(self: object, Y: np.ndarray, nom: str = "LogCE", next: Module = None, previous: Module = None, input: np.ndarray = None) -> None:
        """
        Initialisation de la LogCE.

        Parameters
        ----------
        Y : np.ndarray
            Supervision de la sortie de la LogCE.

        nom : str = "LogCE"
            Nom de la Loss.    

        next:  object = None
            Le module suivant la LogCE.
        
        previous : object = None
            Le module précédant la LogCE.

        input : np.ndarray = None
            Entrée du module.

        Returns
        -------
        None
        """
        assert isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert isinstance(nom, str), "Le nom de la Loss doit être une chaîne de caractères (str)."
        assert next is None or isinstance(next, Module), "Le module suivant (next) doit être un Module ou None."
        assert previous is None or isinstance(previous, Module), "Le module précédant (previous) doit être un Module ou None."
        assert isinstance(input, np.ndarray) or input is None, "L'entrée doit être un np.ndarray."


        super().__init__(nom, Y)
        self.next = next
        self.previous = previous
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None, Y: np.ndarray = None) -> np.ndarray:
        """
        Forward de la LogCE, calcule somme{i: -y_i*log(ŷ_i)}.

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.
        
        Y : np.ndarray = None
            Supervision de la sortie de la LogCE.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        assert Y is None or isinstance(Y, np.ndarray), "La supervision doit être un np.ndarray."
        assert input is None or isinstance(input, np.ndarray), "L'entrée doit être un np.ndarray."

        if input is None:   
            input = self.input
        
        if Y is None:
            Y = self.Y

        return np.sum(-Y*input, axis=1)
    
    
    def compute_gradient(self: object) -> None:
        """
        Fonction permettant le calcul du gradient des sorties par rapport aux entrées du module.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """

        self._gradient_out_in = -self.Y
        self._gradient_out_in = self._gradient_out_in.reshape(self._gradient_out_in.shape[0], self._gradient_out_in.shape[1], 1)

        return