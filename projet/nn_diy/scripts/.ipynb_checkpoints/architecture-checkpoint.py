import numpy as np
from scripts import my_scripts, reseau

class AutoEncoder(reseau.Sequentiel):
    """
    """

    def __init__(self, encoder, decoder):
        """
        """

        self.encoder = reseau.Sequentiel(encoder)
        self.decoder = reseau.Sequentiel(decoder)
        
        super().__init__(encoder + decoder)


    def encoder_forward(self, input: np.ndarray) -> np.ndarray[float]:
        """
        """
        
        for m in self.encoder.modules:
            input = m.forward(input)

        return input


    def decoder_forward(self, input: np.ndarray) -> np.ndarray[float]:
        """
        """
        
        for m in self.decoder.modules:
            input = m.forward(input)

        return input

    def inference(self: object, input: np.ndarray) -> np.ndarray[float]:
        """
        """

        for m in self.modules:
            input = m.forward(input)

        return input