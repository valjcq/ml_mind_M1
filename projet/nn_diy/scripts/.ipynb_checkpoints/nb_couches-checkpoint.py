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

COMP_nb_couches_y = []

batch_size = 100

sequence = [module.Lineaire(d, K)]

for i in range(1, 6):

    print(f"Itérations: {i}")
    
    NN = reseau.Sequentiel("Classification", sequence + [module.Softmax(K)])
    
    OPTIM = optim.Optim(reseau = NN, loss = loss.CE(Y_onehot_train), eps = 0.01, SEED = SEED)
    #EPOCHS, COUTS = my_scripts.SGD(OPTIM, X_train, Y_onehot_train, batch_size, 101, SEED)

    print(sequence)
    
    Ypred = np.array([NN.prediction([x])[0, 0] for x in X_test])

    sequence = sequence[:-1]
    sequence.append(module.Lineaire(d, d))
    sequence.append(module.Tanh(d))
    sequence.append(module.Lineaire(d, K))
    
    COMP_nb_couches_y.append(accuracy_score(Y_test, Ypred))

with open('resultats_nb_couches.pkl', 'wb') as f:
    pkl.dump({
        'COMP_nb_couches_y': COMP_nb_couches_y,
        'COMP_nb_couches_x': COMP_nb_couches_x
    }, f)