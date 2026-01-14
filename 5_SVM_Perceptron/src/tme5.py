import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mltools import plot_data, plot_frontiere, make_grid, gen_arti
import sys

def perceptron_loss(w, X, y):
    scores = np.dot(X, w)
    losses = np.maximum(0, -y * scores)
    return np.mean(losses)  # Moyenne sur tous les exemples


def perceptron_grad(w, X, y):
    scores = np.dot(X, w)
    mask = (y * scores < 0).astype(float)  # 1 si mal classé, 0 sinon
    grad = -np.dot(mask * y, X) / len(y)
    return grad


def proj_poly(datax):
    n, d = datax.shape

    # Ajout du biais (terme constant)
    poly_features = [np.ones((n, 1))]

    # Ajout des termes linéaires
    poly_features.append(datax)

    # Ajout des termes quadratiques et interactions croisées
    for i in range(d):
        poly_features.append(datax[:, i:i+1] ** 2)
        for j in range(i + 1, d):
            poly_features.append((datax[:, i:i+1] * datax[:, j:j+1]))

    return np.hstack(poly_features)


def proj_biais(datax):
    return np.hstack((np.ones((datax.shape[0], 1)), datax))


def proj_gaus(datax, base, sigma):
    # Calcul des distances euclidiennes entre chaque point et chaque centre de base
    distances = np.linalg.norm(datax[:, np.newaxis, :] - base[np.newaxis, :, :], axis=2)

    # Application du noyau gaussien
    return np.exp(- (distances ** 2) / (2 * sigma ** 2))


class Lineaire(object):
    def __init__(self, loss=perceptron_loss, loss_g=perceptron_grad, max_iter=100, eps=0.01, proj=None):
        self.max_iter, self.eps = max_iter, eps
        self.w = None
        self.loss, self.loss_g = loss, loss_g
        self.proj = proj

    def fit(self, datax, datay, testx=None, testy=None, batch_size=None):
        if self.proj is not None:
            datax = self.proj(datax)
            print(f"fit: datax.shape: {datax.shape}")
            if testx is not None:
                testx = self.proj(testx)
        if batch_size is None:
            batch_size = datax.shape[0]
        self.w = np.ones(datax.shape[1])
        print(f'fit: w.shape: {self.w.shape}')
        self.lcost = np.zeros(self.max_iter)
        self.lcost_test = np.zeros(self.max_iter)
        for i in range(self.max_iter):
            data = np.hstack((datax, datay.reshape(-1, 1)))
            np.random.shuffle(data)
            x, y = data[:, :-1], data[:, -1]
            g = 0
            for j in range(0, len(y), batch_size):
                x_batch, y_batch = x[j:min(j + batch_size, len(y))], y[j:min(j + batch_size, len(y))]
                g += self.loss_g(self.w, x_batch, y_batch)
            g = g / (len(y) / batch_size)
            self.w = self.w - self.eps * g
            cost = self.loss(self.w, x, y)
            cost_test = self.loss(self.w, testx, testy) if testx is not None else 0
            self.lcost_test[i] = cost_test
            if cost == 0:
                self.lcost = self.lcost[:i+1]
            else:
                self.lcost[i] = cost
        return self

    def predict(self, datax):
        print(f"datax shape before predict {datax.shape}")
        if self.proj is not None:
            datax = self.proj(datax)
        print(f"datax shape for predict {datax.shape}")
        return np.sign(np.dot(datax, self.w))

    def score(self, datax, datay):
        return np.mean(self.predict(datax) == datay)


def load_usps(fn):
    with open(fn, "r") as f:
        f.readline()
        data = [[float(x) for x in l.split()] for l in f if len(l.split())>2]
    tmp = np.array(data)
    return tmp[:, 1:], tmp[:, 0].astype(int)


def get_usps(l, datax, datay):
    if not isinstance(l, list):
        resx = datax[datay == l, :]
        resy = datay[datay == l]
        return resx, resy
    tmp = list(zip(*[get_usps(i, datax, datay) for i in l]))
    tmpx, tmpy = np.vstack(tmp[0]), np.hstack(tmp[1])
    return tmpx, tmpy


def show_usps(data):
    plt.imshow(data.reshape((16, 16)), interpolation="nearest", cmap="gray")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        uspsdatatrain = "5_SVM_Perceptron/data/USPS_train.txt"
        uspsdatatest = "5_SVM_Perceptron/data/USPS_test.txt"
        print("Loading USPS data")
        alltrainx, alltrainy = load_usps(uspsdatatrain)
        alltestx, alltesty = load_usps(uspsdatatest)
        neg = 9
        pos = 6
        datax, datay = get_usps([neg, pos], alltrainx, alltrainy)
        testx, testy = get_usps([neg, pos], alltestx, alltesty)
        datay = np.where(datay == pos, -1, 1)
        testy = np.where(testy == pos, -1, 1)
        model = Lineaire(max_iter=100, eps=0.1)
        model.fit(datax, datay, testx, testy, batch_size=40)
        plt.plot(model.lcost, label="train set")
        plt.plot(model.lcost_test, label="test set")
        plt.title("Train error")
        plt.legend()
        plt.show()

        datax, datay = gen_arti(data_type=0, epsilon=0.1)
        # Draw 10% random points from datax to use as a base
        indices = np.random.choice(datax.shape[0], size=int(0.1 * datax.shape[0]), replace=False)
        base = datax[indices]
        datax_proj = proj_gaus(datax, base, 1)
        model = Lineaire(max_iter=100, eps=0.1)
        model.fit(datax_proj, datay)
        print(model.w.shape)
        # plot_frontiere(datax_proj, model.predict, step=100)
        # plot_data(datax_proj, datay)
        # plt.show()
    else:
        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.svm import SVC
        from sklearn.model_selection import train_test_split, GridSearchCV
        from sklearn.preprocessing import StandardScaler

        # Génération d'un dataset artificiel (ex: données en demi-lune)
        X, y = gen_arti(data_type=2, epsilon=0.1)

        # Séparation en train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # Normalisation des données
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Définition des paramètres à explorer pour chaque noyau
        param_grid = {
            'linear': {'C': [0.1, 1, 10]},
            'poly': {'C': [0.1, 1, 10], 'degree': [2, 3, 5]},
            'rbf': {'C': [0.1, 1, 10], 'gamma': [0.1, 1, 10]}
        }

        # Dictionnaire pour stocker les résultats
        results = {}

        for kernel in param_grid.keys():
            print(f"Recherche des meilleurs paramètres pour le noyau {kernel}...")

            # Grid Search avec validation croisée
            grid_search = GridSearchCV(SVC(kernel=kernel), param_grid[kernel], cv=5, scoring='accuracy')
            grid_search.fit(X_train, y_train)

            # Meilleurs paramètres et modèle entraîné
            best_params = grid_search.best_params_
            best_model = grid_search.best_estimator_

            # Performance sur train et test
            train_error = 1 - best_model.score(X_train, y_train)
            test_error = 1 - best_model.score(X_test, y_test)

            results[kernel] = {'params': best_params, 'train_error': train_error, 'test_error': test_error}

        # Affichage des erreurs d'apprentissage et de test
        kernels = list(results.keys())
        train_errors = [results[k]['train_error'] for k in kernels]
        test_errors = [results[k]['test_error'] for k in kernels]

        plt.figure(figsize=(8, 5))
        plt.bar(kernels, train_errors, color='blue', alpha=0.6, label="Erreur apprentissage")
        plt.bar(kernels, test_errors, color='red', alpha=0.6, label="Erreur test")
        plt.xlabel("Noyaux SVM")
        plt.ylabel("Taux d'erreur")
        plt.legend()
        plt.title("Comparaison des erreurs pour différents noyaux SVM")
        plt.show()
