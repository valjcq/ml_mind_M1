import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pickle
import pandas as pd


POI_FILENAME = "data/poi-paris.pkl"
parismap = mpimg.imread('data/paris-48.806-2.23--48.916-2.48.jpg')
# coordonnees GPS de la carte
xmin, xmax = 2.23, 2.48  # coord_x min et max
ymin, ymax = 48.806, 48.916  # coord_y min et max
coords = [xmin, xmax, ymin, ymax]


class Density(object):
    def fit(self, data):
        pass

    def predict(self, data):
        pass

    def score(self, data):
        # A compléter : retourne la log-vraisemblance
        return np.sum(np.log(self.predict(data) + 10 ** -10))


class Histogramme(Density):
    def __init__(self, steps=10):
        Density.__init__(self)
        self.steps = steps

    def __str__(self):
        return str(self.H)

    def fit(self, x):
        bins = [np.linspace(xmin, xmax, self.steps + 1), np.linspace(ymin, ymax, self.steps + 1)]
        self.H, self.edges = np.histogramdd(x, bins)

    def predict(self, data):
        lcoords = []
        stepx = self.edges[0][1] - self.edges[0][0]
        stepy = self.edges[1][1] - self.edges[1][0]
        for point in data:
            lcoords.append(to_bin(point, stepx, stepy))
        return np.array([self.H[coords[1]][coords[0]] for coords in lcoords])
   

class KernelDensity(Density):
    def __init__(self, kernel=None, sigma=0.1):
        Density.__init__(self)
        self.kernel = kernel
        self.sigma = sigma

    def fit(self, x):
        self.x = x

    def predict(self, data):
        # A compléter : retourne la densité associée à chaque point de data
        res = np.zeros(len(data))
        for i, point in enumerate(data):
            res[i] = np.sum(self.kernel((point - self.x) / self.sigma)) / (len(self.x) * self.sigma ** len(point))
        return res


class nadaraya(Density):
    def __init__(self, kernel=None, sigma=0.1):
        Density.__init__(self)
        self.kernel = kernel
        self.sigma = sigma

    def fit(self, x, y):
        self.x = x
        self.y = y

    def predict(self, data):
        # A compléter : retourne la densité associée à chaque point de data
        res = np.zeros(len(data))
        for i, point in enumerate(data):
            res[i] = np.sum(self.kernel((point - self.x) / self.sigma) * self.y) / np.sum(self.kernel((point - self.x) / self.sigma))
        return res

def get_density2D(f, data, steps=100):
    """ Calcule la densité en chaque case d'une grille steps x steps dont les bornes sont calculées à partir du min/max de data. Renvoie la grille estimée et la discrétisation sur chaque axe.
    """
    xmin, xmax = data[:, 0].min(), data[:, 0].max()
    ymin, ymax = data[:, 1].min(), data[:, 1].max()
    xlin, ylin = np.linspace(xmin, xmax,steps), np.linspace(ymin, ymax, steps)
    xx, yy = np.meshgrid(xlin, ylin)
    grid = np.c_[xx.ravel(), yy.ravel()]
    res = f.predict(grid).reshape(steps, steps)
    return res, xlin, ylin


def show_density(f, data, steps=100, log=False):
    """ Dessine la densité f et ses courbes de niveau sur une grille 2D calculée à partir de data, avec un pas de discrétisation de steps. Le paramètre log permet d'afficher la log densité plutôt que la densité brute
    """
    res, xlin, ylin = get_density2D(f, data, steps)
    xx, yy = np.meshgrid(xlin, ylin)
    plt.figure()
    show_img()
    if log:
        res = np.log(res+1e-10)
    plt.scatter(data[:, 0], data[:, 1], alpha=0.8, s=3)
    show_img(res)
    plt.colorbar()
    plt.contour(xx, yy, res, 20)


def show_img(img=parismap):
    """ Affiche une matrice ou une image selon les coordonnées de la carte de Paris.
    """
    origin = "lower" if len(img.shape) == 2 else "upper"
    alpha = 0.3 if len(img.shape) == 2 else 1.
    plt.imshow(img, extent=coords, aspect=1.5, origin=origin, alpha=alpha)
    # extent pour controler l'echelle du plan


def load_poi(typepoi, fn=POI_FILENAME):
    """ Dictionaire POI, clé : type de POI, valeur : dictionnaire des POIs de ce type : (id_POI, [coordonnées, note, nom, type, prix])
    Liste des POIs : furniture_store, laundry, bakery, cafe, home_goods_store, 
    clothing_store, atm, lodging, night_club, convenience_store, restaurant, bar
    """
    poidata = pickle.load(open(fn, "rb"))
    data = np.array([[v[1][0][1],v[1][0][0]] for v in sorted(poidata[typepoi].items())])
    note = np.array([v[1][1] for v in sorted(poidata[typepoi].items())])
    return data, note


def to_bin(x, stepx, stepy):
    """
    Donne les indices du quadrillage de bins en fonctions des coordonnées x.
    """
    return int((x[0] - xmin) // stepx), int((x[1] - ymin) // stepy)


def kernel_uniform(x):
    x = np.abs(x) > 0.5  # si x > 0.5 alors True sinon False
    x = x.sum(axis=1) < 0  # Si il y a aucun x > 0.5 alors True sinon False
    return np.where(x, 1, 0)  # Si True alors 1 sinon 0


def kernel_gaussian(x):
    """
    Retourne (2π)**(-d/2)e(-0.5 * ∥x∥**2).
    """
    normx = np.linalg.norm(x, axis=1)
    return (2 * np.pi) ** (-x.shape[1] / 2) * np.exp(-0.5 * normx ** 2)



if __name__ == "__main__":
    plt.ioff()
    # Liste des POIs : furniture_store, laundry, bakery, cafe, home_goods_store, clothing_store, atm, lodging, night_club, convenience_store, restaurant, bar
    # La fonction charge la localisation des POIs dans geo_mat et leur note.
    geo_mat, notes = load_poi("bar")

    # Affiche la carte de Paris
    if False:
        show_img()
    # Affiche les POIs
    if False:
        plt.scatter(geo_mat[:, 0], geo_mat[:, 1], alpha=0.8, s=3)
        # plt.show()
        plt.savefig("paris_bar.png")
        histo = Histogramme(10)
        histo.fit(geo_mat)

        # test de la classe Histogramme avec get_density2D
        res, xlin, ylin = get_density2D(histo, geo_mat, steps=10)

    # test de différentes valeurs de steps avec show_density
    if False:
        show_density(histo, geo_mat, steps=10)
        plt.savefig("density_bar_10.png")
        show_density(histo, geo_mat, steps=20)
        plt.savefig("density_bar_20.png")
        show_density(histo, geo_mat, steps=30)
        plt.savefig("density_bar_30.png")

    # split apprentisage / test
    n = len(geo_mat)
    idx = np.arange(n)
    np.random.shuffle(idx)
    train = idx[:int(n * 0.8)]
    test = idx[int(n * 0.8):]
    print(geo_mat[train].shape)
    print(geo_mat[test].shape)

    # test de la méthode score
    if False:
        for i in range(10, 400, 10):
            print("Steps : ", i)
            histo = Histogramme(i)
            histo.fit(geo_mat[train])
            print("Score on test set")
            print(histo.score(geo_mat[test])/len(test))
            print("Score on train set")
            print(histo.score(geo_mat[train])/len(train))
            print("")

    # KernelDensity with gaussian kernel
    resGaussian = {}
    for sigma in np.linspace(0.001, 0.1, 20):
        print("Sigma : ", sigma)
        kd = KernelDensity(kernel=kernel_gaussian, sigma=sigma)
        kd.fit(geo_mat[train])
        resGaussian[sigma] = kd.score(geo_mat[test])/len(test), kd.score(geo_mat[train])/len(train)
    
    plt.scatter([x for x in resGaussian.keys()], [x[0] for x in resGaussian.values()], label="Gaussian test")
    plt.scatter([x for x in resGaussian.keys()], [x[1] for x in resGaussian.values()], label="Gaussian train")
    plt.legend()
    plt.show()
    plt.savefig("kernel_density.png")

    # KernelDensity with uniform kernel
    resUniform = {}
    for sigma in np.linspace(0.001, 0.1, 20):
        print("Sigma : ", sigma)
        kd = KernelDensity(kernel=kernel_uniform, sigma=sigma)
        kd.fit(geo_mat[train])
        resUniform[sigma] = kd.score(geo_mat[test])/len(test), kd.score(geo_mat[train])/len(train)
    
    plt.scatter([x for x in resUniform.keys()], [x[0] for x in resUniform.values()], label="Uniform test")
    plt.scatter([x for x in resUniform.keys()], [x[1] for x in resUniform.values()], label="Uniform train")
    plt.legend()
    plt.show()
    plt.savefig("kernel_density_uniform.png")

    # Nadaraya
    X_train = geo_mat[train]
    Y_train = notes[train]
    X_test = geo_mat[test]
    Y_test = notes[test]

    model = nadaraya(kernel=kernel_gaussian, sigma=0.1)
    model.fit(X_train, Y_train)
    res = model.predict(X_test)
    print(res)
    print(Y_test)
    mse = np.mean((res - Y_test) ** 2)
    print(mse)
    print(f'MSE : {mse:.4f}')

    y_mean = np.mean(Y_train)
    baseline_mse = np.mean((Y_test - y_mean) ** 2)
    print(f"MSE du modèle de base (prédiction moyenne): {baseline_mse:.4f}")
