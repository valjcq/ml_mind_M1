import numpy as np
from scripts import my_scripts


class Module(object):
    """
    Classe de base d'un module, définissant les attributs communs à chaque module.

    Certains types de modules ne nécessitent pas toutes les fonctionnalitées, d'où la définition d'une variable '''fonction'''.

    Avec 2 valeurs différentes de '''fonction''':
        - COMPUTE
        - TRANSFORMATION
    """

    def __init__(self: object, nom: str, fonction: str, dimensions: tuple, drop_out: float) -> None:
        """
        Initialisation des variables essentielles à chaque module.
        """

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
        A faire
        """

        self._gradient = np.zeros(shape=(self.taille_batch, self.dimensions[0], self.dimensions[1]), dtype=float)
        self._gradient_bias = 0

        return


    def update_parameters(self: object, gradient_step: float = 1e-3) -> None:
        """
        Mets à jour les paramètres avec un gradient_step en faisant la moyenne sur tous les batchs.

        Applique un masque drop_out permettant d'éteindre aléatoirement un neurone pendant l'apprentissage.
        """

        MAJ = np.mean(self._gradient, axis=0)

        drop = np.random.rand(MAJ.shape[1]) < self.drop_out

        MAJ[:, drop] = 0

        self._parameters -= gradient_step*MAJ
        self._bias -= gradient_step*self._gradient_bias

        return
    

    def back_propagation(self: object) -> None:
        """
        """
        self.compute_gradient()

        if self.fonction in ["COMPUTE", "TRANSFORMATION"]:

            if self.fonction == "COMPUTE":
                # shape: (batch, output, features)
                summed_grad = np.sum(self.next._gradient_out_in, axis=2)  # (batch, output)

                # shape: (batch, input, output)
                self._gradient = np.clip(
                    summed_grad[:, np.newaxis, :] * self._gradient_out_parameters,
                    -1e10,
                    1e10
                )

                self._gradient_bias = np.clip(summed_grad, -1e10, 1e10).mean()

            # self._gradient_out_in: (batch, input, output)
            # self.next._gradient_out_in: (batch, output, features)
            # On somme sur features
            sum_out = np.sum(self.next._gradient_out_in, axis=2)  # (batch, output)
            self._gradient_out_in *= sum_out[:, np.newaxis, :]  # broadcasting vers (batch, input, output)

        if self.previous is not None:
            self.previous.back_propagation()

        return


class Lineaire(Module):
    """
    Module linéaire calculant pour '''d_in''' entrées les '''d_out''' sorties linéaires associées.
    """

    def __init__(self: object, d_in: int, d_out: int, drop_out: float = 0, nom: str = "Lineaire", fonction: str = "COMPUTE", input: np.ndarray = None, W: np.ndarray = False, b: float = False) -> None:
        """
        Initialisation du module avec la fonction COMPUTE.
        """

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


    def forward(self: object, input: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul les valeurs des transformations linéaires sur les entrées.
        """

        if input is not None:   return np.dot(input, self._parameters) + self._bias
        else:   return np.dot(self.input, self._parameters) + self._bias
    

    def compute_gradient(self: object) -> None:
        """
        Initialise le gradient, puis calcul le gradient des entrées par rapport aux sorties puis le gradient des sorties par rapport aux paramètres.

        Le gradient des entrées par rapport aux sorties, revient à avoir W.

        Le gradient des sorties par rapport aux paramètres, revient à avoir les entrées.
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
        Initialisation du module avec la fonction COMPUTE.
        """
            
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
        Initialise le gradient, puis calcul le gradient des entrées par rapport aux sorties puis le gradient des sorties par rapport aux paramètres.

        Le gradient des entrées par rapport aux sorties, revient à avoir W.

        Le gradient des sorties par rapport aux paramètres, revient à avoir les entrées.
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
        """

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
        Initialisation du module avec la fonction COMPUTE.
        """
            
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
            Initialise le gradient, puis calcul le gradient des entrées par rapport aux sorties puis le gradient des sorties par rapport aux paramètres.
    
            Le gradient des entrées par rapport aux sorties, revient à avoir W.
    
            Le gradient des sorties par rapport aux paramètres, revient à avoir les entrées.
            """
    
            self._gradient = np.zeros(shape=(self.taille_batch, self.dimensions[0], self.dimensions[1]), dtype=float)
            self._gradient_out_in = np.array([self._parameters.copy() for _ in range(self.taille_batch)])
            
            out_par = []
    
            for minibatch in self.input:
                out_par.append(np.array([minibatch for _ in range(self.dimensions[-1]*self.branches)]).T)
                
            self._gradient_out_parameters = np.array(out_par)
    
            return


class Tanh(Module):
    """
    Module non linéaire de transformation, calculant la tangente hyperbolique.
    """

    def __init__(self: object, d: int, nom: str = "TanH", fonction: str = "TRANSFORMATION", input: np.ndarray = None) -> None:
        """
        Initialisation du module avec la fonction TRANSFORMATION.
        """

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input

        return


    def forward(self: object, input: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul les valeurs des transformations non linéaires sur les entrées.
        """

        if input is not None:   return np.tanh(input)
        else:   return np.tanh(self.input)


    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, revient à une matrice diagonale avec 1 - tanH²(x) sur la diagonale.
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
        Initialisation du module avec la fonction TRANSFORMATION.
        """

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input

        return
    

    def forward(self: object, input: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul les valeurs des transformations non linéaires sur les entrées.
        """
        
        if input is not None:   return 1 / (1 + np.exp(-input))
        else:   return 1 / (1 + np.exp(-self.input))


    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, revient à une matrice diagonale avec S(-X)*S(X) sur la diagonale.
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
        Initialisation du module avec la fonction TRANSFORMATION.
        """

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input
        self.temperature = temperature

        return
    
    def forward(self: object, input: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul les valeurs des transformations non linéaires sur les entrées.
        """

        if input is not None:   return np.exp(self.temperature * input)/np.sum(np.exp(self.temperature * input), axis=-1, keepdims=True)
        else:   return np.exp(self.temperature * self.input)/np.sum(np.exp(self.temperature * self.input), axis=-1, keepdims=True)

    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, ici la matrice n'est pas diagonale car chaque entrée intervient dans toutes les sorties.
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
        Initialisation du module avec la fonction TRANSFORMATION.
        """

        super().__init__(d, temperature, nom, fonction, input)
        self.input = input
        self.temperature = temperature
        self.branches = branches

        return
    
    def forward(self: object, input: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul les valeurs des transformations non linéaires sur les entrées.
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
        Calcule le gradient (jacobien) des sorties par rapport aux entrées,
        en appliquant un softmax par branche.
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

    def __init__(self: object, d: int, temperature: int = 1, nom: str = "Softmax", fonction: str = "TRANSFORMATION", input: np.ndarray = None) -> None:
        """
        Initialisation du module avec la fonction TRANSFORMATION.
        """

        super().__init__(nom, fonction, (d, d), drop_out = 0)
        self.input = input
        self.temperature = temperature

        return
    

    def forward(self, input: np.ndarray = None) -> np.ndarray[float]:
        """
        Calcul les valeurs des transformations non linéaires sur les entrées.
        """

        if input is not None:   return input - np.log(np.sum(np.exp(self.temperature * input), axis=-1, keepdims=True))
        else:   return self.input - np.log(np.sum(np.exp(self.temperature * self.input), axis=-1, keepdims=True))


    def compute_gradient(self: object) -> None:
        """
        Calcul le gradient des entrées par rapport aux sorties, ici la matrice n'est pas diagonale car chaque entrée intervient dans toutes les sorties.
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
