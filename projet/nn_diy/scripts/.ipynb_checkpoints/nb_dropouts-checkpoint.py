from scripts import my_scripts, module, loss, reseau, optim
from sklearn.metrics import classification_report, accuracy_score
import pickle as pkl
import numpy as np

SEED = 12
np.random.seed(SEED)

data = pkl.load(open("data/usps.pkl",'rb'))
X_train = np.array(data["X_train"],dtype=float)
X_test = np.array(data["X_test"],dtype=float)
Y_train = data["Y_train"].reshape(-1, 1)
Y_test = data["Y_test"].reshape(-1, 1)

K = len(np.unique(Y_train))
N, d = X_train.shape

Y_onehot_train = np.eye(K)[Y_train.reshape(-1)]
Y_onehot_test = np.eye(K)[Y_test.reshape(-1)]

COMP_nb_dropouts_loss = []
COMP_nb_dropouts_accuracy = []
COMP_nb_dropouts_x = []

batch_size = 1

for drop in [0.001, 0.01, 0.1, 1]:

    print(f"Itérations: {drop}")
    
    NN = reseau.Sequentiel("Classification", [module.Lineaire(d, K, drop), module.Softmax(K, temperature=0.1)])
    
    OPTIM = optim.Optim(reseau = NN, loss = loss.CE(Y_onehot_train), eps = 0.01, SEED = SEED)
    EPOCHS, COUTS = my_scripts.SGD(OPTIM, X_train, Y_onehot_train, batch_size, 1001, SEED)
    
    Ypred = np.array([NN.prediction([x])[0, 0] for x in X_test])

    COMP_nb_dropouts_loss.append(COUTS)
    COMP_nb_dropouts_accuracy.append(accuracy_score(Y_test, Ypred))
    COMP_nb_dropouts_x.append(f"drop = {drop}")

with open('resultats_nb_dropouts.pkl', 'wb') as f:
    pkl.dump({
        'COMP_nb_dropouts_loss': COMP_nb_dropouts_loss,
        'COMP_nb_dropouts_accuracy': COMP_nb_dropouts_accuracy,
        'COMP_nb_dropouts_x': COMP_nb_dropouts_x
    }, f)
