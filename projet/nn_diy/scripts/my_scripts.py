import numpy as np
from sklearn.datasets import make_blobs
import tqdm
import matplotlib.pyplot as plt
import pandas as pd
from scripts.optim import Optim

COULEURS = [
    "royalblue",
    "tomato",
    "gold",
    "mediumseagreen",
    "orchid",
    "darkorange",
    "deepskyblue",
    "firebrick",
    "mediumslateblue",
    "lightcoral",
    "turquoise",
    "slategray",
    "limegreen",
    "indigo",
    "crimson",
    "dodgerblue",
    "chocolate",
    "darkcyan",
    "hotpink",
    "olivedrab"
]


AA_to_indice = {
    'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4, 'G': 5, 'H': 6, 'I': 7, 'K': 8, 'L': 9,
    'M': 10, 'N': 11, 'P': 12, 'Q': 13, 'R': 14, 'S': 15, 'T': 16, 'V': 17, 'W': 18, 'Y': 19,
    '-': 20#, 'X': 21
}

indice_to_AA = {
    indice: aa for aa, indice in AA_to_indice.items()
}

STRUC_to_indice = {"C": 0, "E": 1, "H": 2, "-": 3}

indice_to_STRUC = {
    indice: s for s, indice in STRUC_to_indice.items()
}


def SGD(optim: Optim, X: np.ndarray, Y: np.ndarray, Xtest: np.ndarray, Ytest: np.ndarray, batch_size: int, episodes: int, seed: int = 12, pas: int = 1) -> tuple:
    """
    Effectue une descente de gradient stochastique (SGD) sur un optimiseur donné.

    Entraîne un réseau à l'aide des données d'entraînement en batchs, pendant un nombre défini d'épisodes.
    Évalue également la performance sur les données de test à intervalles réguliers.

    Parameters
    ----------
    optim : Optim
        Instance de la classe Optim contenant le modèle et la fonction de perte.

    X : np.ndarray
        Données d'entrée pour l'entraînement.

    Y : np.ndarray
        Cibles associées aux données d'entraînement.

    Xtest : np.ndarray
        Données d'entrée pour l'évaluation.

    Ytest : np.ndarray
        Cibles associées aux données de test.

    batch_size : int
        Taille des mini-batchs utilisés lors de l'entraînement.

    episodes : int
        Nombre total de passes sur les données (épisodes d'entraînement).

    seed : int, optional
        Graine pour la reproductibilité des tirages aléatoires. (default: 12)

    pas : int, optional
        Fréquence à laquelle les métriques de test sont évaluées (en nombre d'épisodes). (default: 1)

    Returns
    -------
    tuple
        Deux listes : les erreurs d'entraînement et les erreurs de test mesurées à chaque `pas` épisodes.
    """
    assert isinstance(X, np.ndarray), "'X' doit être un tableau numpy."
    assert isinstance(Y, np.ndarray), "'Y' doit être un tableau numpy."
    assert isinstance(Xtest, np.ndarray), "'Xtest' doit être un tableau numpy."
    assert isinstance(Ytest, np.ndarray), "'Ytest' doit être un tableau numpy."
    assert X.shape[0] == Y.shape[0], "Le nombre d'exemples dans X et Y doit être identique."
    assert Xtest.shape[0] == Ytest.shape[0], "Le nombre d'exemples dans Xtest et Ytest doit être identique."
    assert isinstance(batch_size, int) and batch_size > 0, "'batch_size' doit être un entier strictement positif."
    assert isinstance(episodes, int) and episodes > 0, "'episodes' doit être un entier strictement positif."
    assert isinstance(seed, int), "'seed' doit être un entier."
    assert isinstance(pas, int) and pas > 0, "'pas' doit être un entier strictement positif."

    np.random.seed(seed)

    N = len(X)
    Ntest = len(Xtest)

    EPOCHS = []
    COUT_train = []
    COUT_test = []

    for epoch in tqdm.tqdm(range(episodes), desc="Entrainement"):
        # Mélanger les données d'entraînement au début de chaque époque
        indices = np.random.permutation(N)
        X = X[indices]
        Y = Y[indices]

        valeur_cout = 0

        # On traite les données d'entraînement par batchs
        for i in range(0, N, batch_size):
            xb = X[i:i + batch_size]
            yb = Y[i:i + batch_size]
            optim.chargement(xb, yb)
            optim.optimisation()

            if epoch % pas == 0:
                valeur_cout += np.mean(optim.perte(xb, yb))

        if epoch % pas == 0:
            EPOCHS.append(epoch + 1)
            COUT_train.append(valeur_cout / ((N + batch_size - 1) // batch_size))

            valeur_cout = 0

            # Shuffle test data for evaluation
            indices = np.random.permutation(Ntest)
            Xtest = Xtest[indices]
            Ytest = Ytest[indices]

            # Process test data in batches
            for i in range(0, Ntest, batch_size):
                xb = Xtest[i:i + batch_size]
                yb = Ytest[i:i + batch_size]
                valeur_cout += np.mean(optim.perte(xb, yb))

            COUT_test.append(valeur_cout / ((Ntest + batch_size - 1) // batch_size))

    return EPOCHS, [COUT_train, COUT_test]


def frontiere_neurone(X: np.ndarray, NN: object, fixed_values: np.ndarray = None):
    """
    Affiche la frontière de décision d’un neurone sur les deux premières dimensions de X.
    
    Les dimensions supplémentaires sont fixées soit à 0 soit à fixed_values (si donné).
    """
    d = X.shape[1]

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))

    n_points = xx.ravel().shape[0]

    grid_points = np.zeros((n_points, d))

    grid_points[:, 0] = xx.ravel()
    grid_points[:, 1] = yy.ravel()

    if fixed_values is not None:
        grid_points[:, 2:] = fixed_values[2:]
    
    grid_points = grid_points.reshape(1, -1, d)

    Z = NN.prediction(grid_points)
    Z = Z.reshape(xx.shape)

    return xx, yy, Z
    

def generate_xor_gaussian(N=1000, std=0.5, seed=12):
    np.random.seed(seed)

    centers = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    
    X, labels = make_blobs(n_samples=N, centers=centers, cluster_std=std, random_state=seed)

    Y = (X[:, 0] * X[:, 1] < 0).astype(int)

    return X, Y


def generate_checkerboard(n_samples=1000, grid_size=10):
    x = np.linspace(-1, 1, grid_size)
    y = np.linspace(-1, 1, grid_size)
    xx, yy = np.meshgrid(x, y)
    
    X = np.vstack([xx.ravel(), yy.ravel()]).T
    
    y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        if (int((X[i, 0] + 1) * (grid_size / 2)) + int((X[i, 1] + 1) * (grid_size / 2))) % 2 == 0:
            y[i] = 1
        else:
            y[i] = 0
    
    return X, y

def epoch_loss_plot(
    EPOCHS: list[float],
    COUTS: list[float],
    file: str = "",
    save: bool = False,
    show: bool = True,
    axis=None
) -> plt.Figure:
    
    """
    Affiche l'évolution de la perte (train/test) en fonction des époques.
    Parameters
    ----------
    EPOCHS : list[float]
        Liste des numéros d'époques.
    COUTS : list[list[float]]
        Liste contenant deux listes : les pertes d'entraînement et de test.
    file : str, optional
        Chemin du fichier pour sauvegarder la figure (default: "").
    save : bool, optional
        Si True, sauvegarde la figure dans le fichier indiqué (default: False).
    show : bool, optional
        Si True, affiche la figure (default: True).
    axis : matplotlib.axes.Axes, optional
        Axe matplotlib sur lequel dessiner la courbe (default: None).
        Si None, crée une nouvelle figure.
    Returns
    -------
    fig : matplotlib.figure.Figure
        La figure matplotlib créée ou utilisée.
    """

    if axis is not None:
        ax = axis
        fig = ax.figure
    else:
        fig, ax = plt.subplots()
    for i, cout in enumerate(COUTS):
        L = "train" if i % 2 == 0 else "test"
        ax.plot(EPOCHS, cout, color=COULEURS[i], label=L)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perte")
    ax.set_title("Coût en fonction des EPOCHS")
    ax.legend()

    if save and axis is None:
        fig.savefig(file)
    if show and axis is None:
        plt.show()
    if not show and axis is None:
        plt.close(fig)

    return fig


def comparaison_frontiere(X: np.ndarray, Y: np.ndarray, NN: object, INIT: tuple[np.ndarray], file: str = "", save: bool = False, show: bool = True) -> None:
    """
    """

    _, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].contourf(*INIT, alpha=0.3, cmap='bwr')
    ax[0].scatter(X[:, 0], X[:, 1], c=Y.flatten(), cmap='bwr', edgecolors='k')
    ax[0].set_xlabel("Feature 1")
    ax[0].set_ylabel("Feature 2")
    ax[0].set_title("Frontière de décision initiale")

    ax[1].contourf(*frontiere_neurone(X, NN), alpha=0.3, cmap='bwr')
    ax[1].scatter(X[:, 0], X[:, 1], c=Y.flatten(), cmap='bwr', edgecolors='k')
    ax[1].set_xlabel("Feature 1")
    ax[1].set_ylabel("Feature 2")
    ax[1].set_title("Frontière de décision finale")

    plt.tight_layout()

    if show:
        plt.show()

    if save:
        plt.savefig(file)

    plt.close()

    return


def droite_regression_plot(X: np.ndarray,
                           Y: np.ndarray,
                           INIT: list[float],
                           PRED: list[float],
                           file: str = "",
                           save: bool = False,
                           show: bool = True,
                           ax=None) -> plt.Figure:
    """
    Affiche la droite de régression et les données.

    Parameters
    ----------
    X : np.ndarray
        Données d'entrée.
    Y : np.ndarray
        Valeurs cibles.
    INIT : list[float]
        Valeurs initiales de la droite de régression.
    PRED : list[float]
        Valeurs prédites de la droite de régression.
    file : str, optional
        Nom du fichier pour enregistrer le graphique. (default: "")
    save : bool, optional
        Indique si le graphique doit être enregistré. (default: False)
    show : bool, optional
        Indique si le graphique doit être affiché. (default: True)
    ax : matplotlib.axes.Axes, optional
        Axes sur lesquels dessiner le graphique. (default: None)

    Returns
    -------
    fig : matplotlib.figure.Figure
        La figure matplotlib créée ou utilisée.
    """
    if ax is not None:
        axis = ax
        fig = axis.figure
    else:
        fig, axis = plt.subplots()

    axis.plot(X[:, 0], INIT, label="INITIALE", linestyle="--", alpha=0.5)
    axis.plot(X[:, 0], PRED, label="FINALE", linestyle="--", alpha=0.5)
    axis.scatter(X[:, 0], Y, s=1, c="black")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_title("Données de régression")
    axis.legend()

    if save:
        fig.savefig(file)

    if show and ax is None:
        plt.show()

    if not show and ax is None:
        plt.close(fig)

    return fig


def block_diag_matrice(M, n_blocks):
    """
    """
    m, n = M.shape
    result = np.zeros((m * n_blocks, n * n_blocks), dtype=M.dtype)

    for i in range(n_blocks):
        result[i*m:(i+1)*m, i*n:(i+1)*n] = M

    return result


def block_matrice(blocks):
    """
    """
    K = len(blocks)
    d_in, d_out = blocks[0].shape
    
    big_matrix = np.zeros((K * d_in, K * d_out))

    for k, block in enumerate(blocks):
        row_start = k * d_in
        row_end = row_start + d_in
        col_start = k * d_out
        col_end = col_start + d_out
        big_matrix[row_start:row_end, col_start:col_end] = block

    return big_matrix
    

def lineariser_par_quadtree(X):
    """
    Applique le parcours quadtree récursif à un ensemble de N images 16x16.

    Paramètre :
        X : array de forme (N, 256), chaque ligne étant une image 16x16 aplatie.

    Retour :
        X_out : array (N, 256) avec pixels réordonnés récursivement par quadrant.
    """

    def parcours_quadrant(img):
        H, W = img.shape
        if H == 2 and W == 2:
            return img.flatten(order='C')

        if H % 2 != 0 or W % 2 != 0:
            raise ValueError("Les dimensions doivent être divisibles par 2 à chaque étape.")

        h2, w2 = H // 2, W // 2
        quadrants = [
            img[:h2, :w2],   # Haut gauche
            img[:h2, w2:],   # Haut droite
            img[h2:, :w2],   # Bas gauche
            img[h2:, w2:],   # Bas droite
        ]
        return np.concatenate([parcours_quadrant(q) for q in quadrants])

    # Vérification de forme
    N, D = X.shape
    assert D == 256, "Chaque image doit avoir 256 pixels (16x16)."

    # Appliquer la transformation à chaque image
    X_out = np.zeros_like(X)
    for i in range(N):
        img = X[i].reshape(16, 16)
        X_out[i] = parcours_quadrant(img)

    return X_out


def reconstruire_par_quadtree(vecteur):
    """
    Reconstitue une image 16x16 depuis un vecteur (256,) 
    organisé selon un parcours récursif en quadtree.
    """

    def reconstruire_bloc(vec, H, W):
        if H == 2 and W == 2:
            # Recrée le bloc 2x2 depuis 4 pixels
            bloc = np.array(vec[:4]).reshape(2, 2)
            return bloc, vec[4:]

        # Taille de chaque quadrant
        h2, w2 = H // 2, W // 2

        # Recurse sur les 4 quadrants
        q1, vec = reconstruire_bloc(vec, h2, w2)  # haut gauche
        q2, vec = reconstruire_bloc(vec, h2, w2)  # haut droite
        q3, vec = reconstruire_bloc(vec, h2, w2)  # bas gauche
        q4, vec = reconstruire_bloc(vec, h2, w2)  # bas droite

        # Réassemble les quadrants
        top = np.hstack((q1, q2))
        bottom = np.hstack((q3, q4))
        bloc = np.vstack((top, bottom))

        return bloc, vec

    image, _ = reconstruire_bloc(vecteur, int(np.sqrt(len(vecteur))), int(np.sqrt(len(vecteur))))
    return image


def dataset_protein(N=100, seed=12):
    """
    """
    df = pd.read_csv("data/protein_filtered.csv")
    
    seq_numerique = [list(map(lambda x: AA_to_indice[x], ss.seq)) for ss in df.itertuples()]
    struc_numerique = [list(map(lambda x: STRUC_to_indice[x], ss.sst3)) for ss in df.itertuples()]

    np.random.seed(seed)
    indices = np.random.choice(len(seq_numerique), size=N, replace=False)

    seq_numerique = [seq_numerique[i] for i in indices]
    struc_numerique = [struc_numerique[i] for i in indices]

    OHSEQ = [np.eye(len(AA_to_indice))[seq] for seq in seq_numerique]
    OHSTRUC = [np.eye(len(STRUC_to_indice))[struc] for struc in struc_numerique]

    return seq_numerique, OHSEQ, struc_numerique, OHSTRUC
    

def fenetre_contexte(seq, alphabet, k):
    """
    """
    seq = np.array(seq)
    fenetre = len(alphabet)

    ligne = seq.reshape(len(seq) // fenetre, fenetre)

    OHCONTEXTE = []
    OHY = []

    if "-" in alphabet:
        padding = np.eye(fenetre)[alphabet["-"]]
    else:
        padding = np.zeros(fenetre)

    for i in range(len(ligne)):
        contexte = []
        for j in range(i - k, i + k + 1):
            if i == j:
                continue
            if 0 <= j < len(ligne):
                contexte.append(ligne[j])
            else:
                contexte.append(padding)
        OHCONTEXTE.append(np.concatenate(contexte))
        OHY.append(ligne[i])

    return OHCONTEXTE, OHY


def dataset_contexte(K, N=100, seed=12):
    """
    """
    XNUM_prot, XOH_prot, XNUM_struc, XOH_struc = dataset_protein(N, seed)

    XOH_contexte_prot, YOH_contexte_prot = [], []
    XOH_contexte_struc, YOH_contexte_struc = [], []

    for seq in XOH_prot:
        locXOH, locYOH = fenetre_contexte(seq, AA_to_indice, K)
        XOH_contexte_prot.extend(locXOH)
        YOH_contexte_prot.extend(locYOH)

    for seq in XOH_struc:
        locXOH, locYOH = fenetre_contexte(seq, STRUC_to_indice, K)
        XOH_contexte_struc.extend(locXOH)
        YOH_contexte_struc.extend(locYOH)

    return (
        np.array(XOH_contexte_prot),
        np.array(YOH_contexte_prot),
        np.array(XOH_contexte_struc),
        np.array(YOH_contexte_struc)
    )


def valeur_la_plus_citee(vecteur: np.ndarray) -> int:
    valeurs, comptes = np.unique(vecteur, return_counts=True)
    indice_max = np.argmax(comptes)
    return valeurs[indice_max]

def ajouter_bruit_vecteurs(X, K, min_bruit=-3, max_bruit=3):
    """
    """
    X_bruite = X.copy()
    N, D = X.shape

    for i in range(N):
        indices = np.random.choice(D, size=K, replace=False)
        bruit = np.random.uniform(min_bruit, max_bruit, size=K)
        X_bruite[i, indices] += bruit

    return X_bruite

def label_bars(bars):
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{width:.2f}', va='center', fontsize=9)