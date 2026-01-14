import numpy as np
from scripts.reseau import Sequentiel

class AutoEncoder(Sequentiel):
    """
    Architecture d'auto-encoder, composé de deux sous-réseaux:

        - encoder: le premier réseau d'entré.

        - decoder: le deuxième réseau de sortie.
    
    L'entrainement est en end2end.
    """


    def __init__(self: object, encoder: list, decoder: list) -> None:
        """
        Fonction d'initialisation de l'auto-encoder.

        Parameters
        ----------
        encoder : list
            Liste des modules formant le réseau "encoder".

        decoder : list
            Liste des modules formant le réseau "decoder".

        Returns
        -------
        None
        """

        self.encoder = Sequentiel(encoder)
        self.decoder = Sequentiel(decoder)
        
        super().__init__(encoder + decoder)

        return None


    def encoder_forward(self: object, input: np.ndarray) -> np.ndarray:
        """
        Forward de l'encoder.

        Parameters
        ----------
        input : np.ndarray
            Array contenant l'entré du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        
        for m in self.encoder.modules:
            input = m.forward(input)

        return input


    def decoder_forward(self: object, input: np.ndarray) -> np.ndarray:
        """
        Forward du decoder.

        Parameters
        ----------
        input : np.ndarray
            Array contenant l'entré du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        
        for m in self.decoder.modules:
            input = m.forward(input)

        return input
    

    def inference(self: object, input: np.ndarray) -> np.ndarray:
        """
        Forward de tout le réseau.

        Parameters
        ----------
        input : np.ndarray
            Array contenant l'entré du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        
        for m in self.modules:
            input = m.forward(input)

        return input