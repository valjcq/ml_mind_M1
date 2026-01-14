import numpy as np
from scripts import my_scripts


class Module(object):
    """
    Classe de base d'un module, définissant les attributs communs à chaque module.

    Certains types de modules ne nécessitent pas toutes les fonctionnalitées, d'où la définition d'une variable '''fonction'''.

    Avec 2 valeurs différentes de "fonction":
        - COMPUTE
        - TRANSFORMATION
    """


    def __init__(self: object, nom: str, fonction: str, dimensions: tuple, drop_out: float) -> None:
        """
        Initialisation d'un Module.

        Parameters
        ----------
        nom : str
            Nom de la Loss.
        
        fonction : str
            Fonction du module, COMPUTE ou TRANSFORMATION.
        
        dimensions : tuple
            Tuple définissant la dimension d'entrée et de sortie.

        drop_out : float
            Probabilité d'éteindre un neurone pendant l'apprentissage.

        Returns
        -------
        None
        """
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(dimensions, np.ndarray) or isinstance(dimensions, tuple) or isinstance(dimensions, list), "Les dimensions sont stockées dans un Array-like."
        assert len(dimensions) == 2, "Il ne doit y avoir que deux dimensions."
        assert isinstance(dimensions[0], int) and isinstance(dimensions[1], int), "Les dimensions doivent être des entiers."
        assert 0 <= drop_out <= 1, "Le drop-out est compris entre 0 et 1."

        self.nom = nom
        self.next = None
        self.previous = None
        self._parameters = None
        self._bias = None
        self._gradient = None
        self._gradient_bias = None
        self.dimensions = dimensions
        self.fonction = fonction
        self._gradient = np.zeros(shape=dimensions, dtype=float)
        self._gradient_bias = 0
        self._parameters = np.zeros(shape=dimensions, dtype=float)
        self._bias = 0
        self.taille_batch = None
        self.drop_out = drop_out

        return
    

    def zero_grad(self: object) -> None:
        """
        Mets à zéro le gradient.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self._gradient = np.zeros(shape=(self.taille_batch, self.dimensions[0], self.dimensions[1]), dtype=float)
        self._gradient_bias = 0

        return


    def update_parameters(self: object, gradient_step: float = 1e-3) -> None:
        """
        Mets à jour les paramètres avec un gradient_step en faisant la moyenne sur tous les batchs.

        Applique un masque drop_out permettant d'éteindre aléatoirement un neurone pendant l'apprentissage.

        Parameters
        ----------
        gradient_step : float = 1e-3
            Pas de mise à jour du gradient.
        
        Returns
        -------
        None
        """
        assert isinstance(gradient_step, int) or isinstance(gradient_step, float), "La valeur du pas de gradient doit être numérique."

        MAJ = np.mean(self._gradient, axis=0)

        drop = np.random.rand(MAJ.shape[1]) < self.drop_out

        MAJ[:, drop] = 0

        self._parameters -= gradient_step*MAJ
        self._bias -= gradient_step*self._gradient_bias

        return
    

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

        if self.fonction in ["COMPUTE", "TRANSFORMATION"]:
            assert self.next is not None, "Le module 'next' doit être défini pour COMPUTE ou TRANSFORMATION."
            assert hasattr(self.next, "_gradient_out_in"), "'next' doit avoir fait sa mise à jour avant."
            assert isinstance(self.next._gradient_out_in, np.ndarray), "'_gradient_out_in' doit être un tableau numpy."

        if self.fonction == "COMPUTE":
            assert isinstance(self._gradient_out_parameters, np.ndarray), "'_gradient_out_parameters' doit être un tableau numpy."

        if self.fonction == "COMPUTE":
            summed_grad = np.sum(self.next._gradient_out_in, axis=2)
            assert summed_grad.shape[0] == self._gradient_out_parameters.shape[0], "Incompatibilité dans la dimension batch."
            assert summed_grad.shape[1] == self._gradient_out_parameters.shape[2], "Incompatibilité dans les dimensions de gradient."

        if self.fonction in ["COMPUTE", "TRANSFORMATION"]:

            if self.fonction == "COMPUTE":

                self._gradient = np.clip(
                    summed_grad[:, np.newaxis, :] * self._gradient_out_parameters,
                    -1e10,
                    1e10
                )

                self._gradient_bias = np.clip(summed_grad, -1e10, 1e10).mean()

            sum_out = np.sum(self.next._gradient_out_in, axis=2)
            self._gradient_out_in *= sum_out[:, np.newaxis, :]

        if self.previous is not None:
            self.previous.back_propagation()

        return



class Lineaire(Module):
    """
    Module linéaire calculant pour "d_in" entrées les "d_out" sorties linéaires associées.
    """

    def __init__(self: object, d_in: int, d_out: int, drop_out: float = 0, nom: str = "Lineaire", fonction: str = "COMPUTE", input: np.ndarray = None, W: np.ndarray = False, b: float = False) -> None:
        """
        Initialisation d'un module Linéaire.

        Parameters
        ----------
        d_in : int
            Dimension des entrées.
        
        d_out : int
            Dimension des sorties.
        
        drop_out : float = 0
            Drop_out de la couche.
        
        nom : str = "Lineaire"
            Nom de la couche.
        
        fonction : str = "COMPUTE"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.
        
        W : np.ndarray = False
            Poids de la couche, si False alors automatiquement initialisé en random normal.
        
        b : float = False
            Biais de la couche, si False alors automatiquement initialisé à 0.

        Returns
        -------
        None
        """
        assert isinstance(d_in, int) and isinstance(d_out, int) and d_in >= 1 and d_out >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert 0 <= drop_out <= 1, "Le drop-out est compris entre 0 et 1."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(W, np.ndarray) or (isinstance(W, bool) and W == False), "Les paramètres doivent être un Array de dimension (d_in, d_out) ou W == False."
        assert isinstance(b, float) or isinstance(b, int) or b == False, "Le biais doit être numérique ou égal à False."

        super().__init__(nom, fonction, (d_in, d_out), drop_out)
        self.input = input
        self.drop_out = drop_out

        if type(W) == bool and W == False:
            self._parameters = np.random.normal(loc=0, scale=1, size=(d_in, d_out))
            self._bias = 0
        else:
            self._parameters = W
            self._bias = b

        return


    def forward(self: object, input: np.ndarray = None) -> np.ndarray:
        """
        Forward de linéaire, calcule (W.input + b).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        assert not (input is None and self.input is None), "Au moins un input doit être non None."
        assert isinstance(self._parameters, np.ndarray), "Les paramètres doivent être stockés dans un Array."

        if input is not None:
            assert input.shape[-1] == self._parameters.shape[0], "Les dimensions de l'input et des paramètres ne sont pas compatibles."
        
        else:
            assert self.input.shape[-1] == self._parameters.shape[0], "Les dimensions du self.input et des paramètres sont pas compatibles."

        if input is not None:   return np.dot(input, self._parameters) + self._bias
        else:   return np.dot(self.input, self._parameters) + self._bias
    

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
        self._gradient = np.zeros(shape=(self.taille_batch, self.dimensions[0], self.dimensions[1]), dtype=float)
        self._gradient_out_in = np.array([self._parameters.copy() for _ in range(self.taille_batch)])
        
        out_par = []

        for minibatch in self.input:
            out_par.append(np.array([minibatch for _ in range(self.dimensions[-1])]).T)
            
        self._gradient_out_parameters = np.array(out_par)

        return



class partage_Lineaire(Lineaire):
    """
    Module linéaire calculant pour '''d_in''' entrées les '''d_out''' pour chaque branches d'entrée en partageant les poids.
    """
    
    def __init__(self: object, d_in: int, d_out: int, drop_out: float = 0, branches: int = 1, nom: str = "partage_Lineaire", fonction: str = "COMPUTE", input: np.ndarray = None, W: np.ndarray = False, b: float = False) -> None:
        """
        Initialisation d'un module Linéaire dont les poids sont partagées sur toutes les branches.

        Parameters
        ----------
        d_in : int
            Dimension des entrées d'une branche.
        
        d_out : int
            Dimension des sorties d'une branche.
        
        drop_out : float = 0
            Drop_out de la couche.

        branches : int = 1
            Nombre de branches nécessaires pour séparer l'entrée.
        
        nom : str = "partage_Lineaire"
            Nom de la couche.
        
        fonction : str = "COMPUTE"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.
        
        W : np.ndarray = False
            Poids de la couche, si False alors automatiquement initialisé en random normal.
        
        b : float = False
            Biais de la couche, si False alors automatiquement initialisé à 0.

        Returns
        -------
        None
        """
        assert isinstance(d_in, int) and isinstance(d_out, int) and d_in >= 1 and d_out >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert 0 <= drop_out <= 1, "Le drop-out est compris entre 0 et 1."
        assert isinstance(branches, int) and branches >= 1, "Le nombre de branches doit être un entier supérieur ou égal à 1."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(W, np.ndarray) or (isinstance(W, bool) and W == False), "Les paramètres doivent être un Array de dimension (d_in, d_out) ou W == False."
        assert isinstance(b, float) or isinstance(b, int) or b == False, "Le biais doit être numérique ou égal à False."
            
        self.branches = branches
        
        if not W:
            base = np.random.normal(loc=0, scale=1, size=(d_in, d_out))
            self._parameters = my_scripts.block_diag_matrice(base, self.branches)
            self._bias = 0
        else:
            self._parameters = W
            self._bias = b

        super().__init__(d_in, d_out, drop_out, nom, fonction, input, self._parameters, self._bias)

        return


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
        self._gradient = np.zeros(shape=(self.taille_batch, self.dimensions[0], self.dimensions[1]), dtype=float)
        self._gradient_out_in = np.array([self._parameters.copy() for _ in range(self.taille_batch)])
        
        out_par = []

        for minibatch in self.input:
            out_par.append(np.array([minibatch for _ in range(self.dimensions[-1]*self.branches)]).T)
            
        self._gradient_out_parameters = np.array(out_par)

        return
        

    def update_parameters(self: object, gradient_step: float = 1e-3) -> None:
        """
        Mets à jour les paramètres avec un gradient_step en faisant la moyenne sur tous les batchs.

        Applique un masque drop_out permettant d'éteindre aléatoirement un neurone pendant l'apprentissage.

        Parameters
        ----------
        gradient_step : float = 1e-3
            Pas de mise à jour du gradient.
        
        Returns
        -------
        None
        """
        assert isinstance(gradient_step, int) or isinstance(gradient_step, float), "La valeur du pas de gradient doit être numérique."

        din, dout, branches = self.dimensions[0], self.dimensions[-1], self.branches
        
        wise = np.zeros((self.taille_batch, din, dout), dtype=float)

        for batch in range(self.taille_batch):
            for i in range(branches):
                wise[batch, :, :] += self._gradient[batch, i*din:(i+1)*din, i*dout:(i+1)*dout]

        MAJ = np.mean(wise, axis=0)

        drop = np.random.rand(MAJ.shape[1]) < self.drop_out

        MAJ[:, drop] = 0

        base = self._parameters[:din, :dout] - gradient_step*MAJ
        self._parameters = my_scripts.block_diag_matrice(base, self.branches)
        self._bias -= gradient_step*self._gradient_bias

        return
    


class non_partage_Lineaire(Lineaire):
    """
    Module linéaire calculant pour '''d_in''' entrées les '''d_out''' pour chaque branches d'entrée sans partager les poids.
    """
    

    def __init__(self: object, d_in: int, d_out: int, drop_out: float = 0, branches: int = 1, nom: str = "non_partage_Lineaire", fonction: str = "COMPUTE", input: np.ndarray = None, W: np.ndarray = False, b: float = False) -> None:
        """
        Initialisation d'un module Linéaire dont les poids ne sont pas partagées sur toutes les branches.

        Parameters
        ----------
        d_in : int
            Dimension des entrées d'une branche.
        
        d_out : int
            Dimension des sorties d'une branche.
        
        drop_out : float = 0
            Drop_out de la couche.

        branches : int = 1
            Nombre de branches nécessaires pour séparer l'entrée.
        
        nom : str = "non_partage_Lineaire"
            Nom de la couche.
        
        fonction : str = "COMPUTE"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.
        
        W : np.ndarray = False
            Poids de la couche, si False alors automatiquement initialisé en random normal.
        
        b : float = False
            Biais de la couche, si False alors automatiquement initialisé à 0.

        Returns
        -------
        None
        """
        assert isinstance(d_in, int) and isinstance(d_out, int) and d_in >= 1 and d_out >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert 0 <= drop_out <= 1, "Le drop-out est compris entre 0 et 1."
        assert isinstance(branches, int) and branches >= 1, "Le nombre de branches doit être un entier supérieur ou égal à 1."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(W, np.ndarray) or (isinstance(W, bool) and W == False), "Les paramètres doivent être un Array de dimension (d_in, d_out) ou W == False."
        assert isinstance(b, float) or isinstance(b, int) or b == False, "Le biais doit être numérique ou égal à False."
            
        self.branches = branches
        
        if not W:
            blocks = [np.random.normal(0, 1, size=(d_in, d_out)) for _ in range(self.branches)]
            self._parameters = my_scripts.block_matrice(blocks)
            self._bias = 0
        else:
            self._parameters = W
            self._bias = b

        super().__init__(d_in, d_out, drop_out, nom, fonction, input, self._parameters, self._bias)

        return

    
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
        self._gradient = np.zeros(shape=(self.taille_batch, self.dimensions[0], self.dimensions[1]), dtype=float)
        self._gradient_out_in = np.array([self._parameters.copy() for _ in range(self.taille_batch)])
        
        out_par = []

        for minibatch in self.input:
            out_par.append(np.array([minibatch for _ in range(self.dimensions[-1]*self.branches)]).T)

        self._gradient_out_parameters = np.array(out_par) * my_scripts.block_diag_matrice(np.ones((self.dimensions[0], self.dimensions[1])), self.branches)

        return



class Tanh(Module):
    """
    Module non linéaire de transformation, calculant la tangente hyperbolique.
    """

    def __init__(self: object, d: int, nom: str = "TanH", fonction: str = "TRANSFORMATION", input: np.ndarray = None) -> None:
        """
        Initialisation d'un module tangente hyperbolique.

        Parameters
        ----------
        d : int
            Dimension des entrées.
        
        nom : str = "TanH"
            Nom de la couche.
        
        fonction : str = "TRANSFORMATION"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.

        Returns
        -------
        None
        """
        assert isinstance(d, int) and d >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(input, np.ndarray) or input is None, "L'input doit être un Array ou None."

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input

        return


    def forward(self: object, input: np.ndarray = None) -> np.ndarray:
        """
        Forward non linéaire, calcule tanH(input).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        if input is not None:   return np.tanh(input)
        else:   return np.tanh(self.input)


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
        tanh = np.tanh(self.input)
        tanh_d = 1 - tanh ** 2

        self._gradient_out_in = np.array([np.diagflat(ligne) for ligne in tanh_d])

        return
    

class Sigmoide(Module):
    """
    Module non linéaire de transformation, calculant la sigmoïde.
    """

    def __init__(self, d: int, nom: str = "Sigmoide", fonction: str = "TRANSFORMATION", input: np.ndarray = None):
        """
        Initialisation d'un module sigmoïde.

        Parameters
        ----------
        d : int
            Dimension des entrées.
        
        nom : str = "Sigmoide"
            Nom de la couche.
        
        fonction : str = "TRANSFORMATION"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.

        Returns
        -------
        None
        """
        assert isinstance(d, int) and d >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(input, np.ndarray) or input is None, "L'input doit être un Array ou None."

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None) -> np.ndarray:
        """
        Forward non linéaire, calcule Sigm(input).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        if input is not None:   return 1 / (1 + np.exp(-input))
        else:   return 1 / (1 + np.exp(-self.input))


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
        sigmoide = 1 / (1 + np.exp(-self.input))
        sigmoide_d = (1 - sigmoide) * sigmoide

        self._gradient_out_in = np.array([np.diagflat(ligne) for ligne in sigmoide_d])

        return


class Softmax(Module):
    """
    Module non linéaire de transformation, calculant le Softmax.
    """

    def __init__(self: object, d: int, temperature: int = 1, nom: str = "Softmax", fonction: str = "TRANSFORMATION", input: np.ndarray = None) -> None:
        """
        Initialisation d'un module softmax.

        Parameters
        ----------
        d : int
            Dimension des entrées.

        temperature : int = 1
            Temperature dans le softmax.
        
        nom : str = "Softmax"
            Nom de la couche.
        
        fonction : str = "TRANSFORMATION"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.

        Returns
        -------
        None
        """
        assert isinstance(d, int) and d >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert isinstance(temperature, int) or isinstance(temperature, float), "La température doit être numérique."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(input, np.ndarray) or input is None, "L'input doit être un Array ou None."

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input
        self.temperature = temperature

        return
    
    def forward(self: object, input: np.ndarray = None) -> np.ndarray:
        """
        Forward non linéaire, calcule Softmax(input).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        if input is not None:   return np.exp(self.temperature * input)/np.sum(np.exp(self.temperature * input), axis=-1, keepdims=True)
        else:   return np.exp(self.temperature * self.input)/np.sum(np.exp(self.temperature * self.input), axis=-1, keepdims=True)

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
        softmax = np.exp(self.temperature*self.input) / np.sum(np.exp(self.temperature*self.input), axis=-1, keepdims=True)
        
        derive = []

        for minibatch in softmax:
            mat = -self.temperature * np.dot(minibatch.reshape(-1, 1), minibatch.reshape(-1, 1).T)
            np.fill_diagonal(mat, 0)
            diag = np.diag(minibatch)
            c = self.temperature*diag*(1 - diag)
            mat += c
            derive.append(mat)

        self._gradient_out_in = np.array(derive)

        return



class branches_Softmax(Softmax):
    """
    Module non linéaire de transformation, calculant le Softmax.
    """

    def __init__(self: object, d: int, temperature: int = 1, branches: int = 1, nom: str = "branches_Softmax", fonction: str = "TRANSFORMATION", input: np.ndarray = None) -> None:
        """
        Initialisation d'un module softmax par branches.

        Parameters
        ----------
        d : int
            Dimension des entrées.

        temperature : int = 1
            Temperature dans le softmax.

        branches : int = 1
            Nombre de branches pour le softmax.
        
        nom : str = "branches_Softmax"
            Nom de la couche.
        
        fonction : str = "TRANSFORMATION"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.

        Returns
        -------
        None
        """
        assert isinstance(d, int) and d >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert isinstance(temperature, int) or isinstance(temperature, float), "La température doit être numérique."
        assert isinstance(branches, int) and branches >= 1, "Le nombre de branches doit être un entier supérieur ou égal à 1."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(input, np.ndarray) or input is None, "L'input doit être un Array ou None."

        super().__init__(d, temperature, nom, fonction, input)
        self.input = input
        self.temperature = temperature
        self.branches = branches

        return
    
    def forward(self: object, input: np.ndarray = None) -> np.ndarray:
        """
        Forward non linéaire, calcule Softmax(input).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        if input is None:
            input = self.input
            
        taille_branche = self.dimensions[0] // self.branches
        reshaped = input.reshape(-1, self.branches, taille_branche)

        exps = np.exp(self.temperature * (reshaped - np.max(reshaped, axis=-1, keepdims=True)))
        softmaxed = exps / np.sum(exps, axis=-1, keepdims=True)

        output = softmaxed.reshape(-1, self.dimensions[0])
        
        return output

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
        input = self.input
        d = input.shape[-1]
        branches = self.branches
        
        taille_branche = d // branches
        batch_size = input.shape[0] if input.ndim > 1 else 1
        input = input.reshape(batch_size, d)
    
        reshaped = input.reshape(batch_size, branches, taille_branche)
        exps = np.exp(self.temperature * (reshaped - np.max(reshaped, axis=-1, keepdims=True)))
        softmax = exps / np.sum(exps, axis=-1, keepdims=True)
    
        derive = []
    
        for batch in range(batch_size):
            bloc_jacobiens = []
    
            for b in range(branches):
                s = softmax[batch, b]
                jacob = -self.temperature * np.outer(s, s)
                np.fill_diagonal(jacob, 0)
                diag = np.diag(s)
                jacob += self.temperature * diag * (1 - diag)
                bloc_jacobiens.append(jacob)
    
            mat_finale = np.block([
                [bloc_jacobiens[i] if i == j else np.zeros((taille_branche, taille_branche))
                 for j in range(branches)]
                for i in range(branches)
            ])
            derive.append(mat_finale)
    
        self._gradient_out_in = np.array(derive)
        return


class LogSoftmax(Module):
    """
    Module non linéaire de transformation, calculant le LogSoftmax.
    """

    def __init__(self: object, d: int, temperature: int = 1, nom: str = "LogSoftmax", fonction: str = "TRANSFORMATION", input: np.ndarray = None) -> None:
        """
        Initialisation d'un module log-softmax.

        Parameters
        ----------
        d : int
            Dimension des entrées.

        temperature : int = 1
            Temperature dans le log-softmax.
        
        nom : str = "LogSoftmax"
            Nom de la couche.
        
        fonction : str = "TRANSFORMATION"
            Fonction de la couche.
        
        input : np.ndarray = None
            Entrée de la couche.

        Returns
        -------
        None
        """
        assert isinstance(d, int) and d >= 1, "Les dimensions doivent être des entiers supérieurs ou égales à 1."
        assert isinstance(temperature, int) or isinstance(temperature, float), "La température doit être numérique."
        assert isinstance(nom, str), "Le nom du module doit être une chaîne de caractères (str)."
        assert isinstance(fonction, str), "La fonction du module doit être une chaîne de caractères (str)."
        assert isinstance(input, np.ndarray) or input is None, "L'input doit être un Array ou None."

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input
        self.temperature = temperature

        return
    

    def forward(self, input: np.ndarray = None) -> np.ndarray:
        """
        Forward non linéaire, calcule LogSoftmax(input).

        Parameters
        ----------
        input : np.ndarray = None
            Array contenant l'entrée du forward.

        Returns
        -------
        np.ndarray
            Résultat du forward.
        """
        if input is not None:   return input - np.log(np.sum(np.exp(self.temperature * input), axis=-1, keepdims=True))
        else:   return self.input - np.log(np.sum(np.exp(self.temperature * self.input), axis=-1, keepdims=True))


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
        softmax = np.exp(self.temperature*self.input) / np.sum(np.exp(self.temperature*self.input), axis=-1, keepdims=True)
        
        derive = []
        ID = np.eye(len(self.input[0]))

        for minibatch in softmax:
            grad = self.temperature * np.tile(minibatch, (len(self.input[0]), 1)).T
            grad = ID - grad
            derive.append(grad)

        self._gradient_out_in = np.array(derive)

        return