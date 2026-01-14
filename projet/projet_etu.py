import numpy as np
import pickle
import USPS
from tqdm import tqdm

class Loss():
    def forward(self, y: np.ndarray, yhat: np.ndarray) -> float:
        """
        Compute the loss between the true values and predicted values.

        :param y: np.ndarray
            Array of shape (n, d) representing the true values.
        :param yhat: np.ndarray
            Array of shape (n, d) representing the predicted values.
        :return: float
            The loss as a single scalar value.
        """
        raise NotImplementedError("This method should be overridden by subclasses")
    
    def backward(self, y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
        """
        Compute the gradient of the loss with respect to yhat.

        :param y: np.ndarray
            Array of shape (n, d) representing the true values.
        :param yhat: np.ndarray
            Array of shape (n, d) representing the predicted values.
        :return: np.ndarray
            The gradient of the loss with respect to yhat.
        """
        raise NotImplementedError("This method should be overridden by subclasses")


class MSELoss(Loss):
    def forward(self, y: np.ndarray, yhat: np.ndarray) -> float:
        """
        Calculate the mean squared error (MSE) between the true values and predicted values.

        The MSE is computed as the squared difference between the true values (y)
        and the predicted values (yhat).

        :param y: np.ndarray
            Array of shape (n, d) representing the true values.
        :param yhat: np.ndarray
            Array of shape (n, d) representing the predicted values.
        :return: float
            The mean squared error as a single scalar value.
        :raises AssertionError:
            If the shapes of y and yhat do not match.
        """
        assert y.shape == yhat.shape, "Shapes of y and yhat must be the same" \
            " but got {} and {}".format(y.shape, yhat.shape)
        return (y - yhat) ** 2

    def backward(self, y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
        """
        Compute the derivative of the loss with respect to yhat
        according to the formula -2/n * (y - yhat)

        :param y: array of shape (n, d)
            the true values
        :param yhat: array of shape (n, d)
            the predicted values
        :return: array of shape (n)
            the derivative of the loss with respect to yhat
        """
        # Check that the shapes are correct
        assert y.shape == yhat.shape, "Shapes of y and yhat must be the same" \
            " but got {} and {}".format(y.shape, yhat.shape)
        return -2 * (y - yhat)


class CrossEntropyLoss(Loss):
    """
    Computing the cross-entropy loss between the true labels and predicted logits.
    We use the log softmax function to stabilize the computation.
    Then we compute the cross-entropy loss as the negative log of the softmax probabilities
    for the true labels.
    """
    def __init__(self):
        self.y_true = None
        self.log_softmax = None

    def forward(self, y_true: np.ndarray, logits: np.ndarray) -> float:
        """
        Compute the cross-entropy loss between the true labels and predicted logits.

        :param y_true: np.array shape (n,) 
            True labels (class indices)
        :param logits: np.array shape (n, C) 
            Raw output of the net (before softmax)

        :return: float
            The cross-entropy loss as a single scalar value.
        """
        # setting the true labels as an attribute
        # to access it in the backward function
        self.y_true
        # taking the best score
        logits_max = np.max(logits, axis=1, keepdims=True)
        # normalizing the logits over the max score
        stabilized_logits = logits - logits_max
        # computing the log softmax
        log_sum_exp = np.log(np.sum(np.exp(stabilized_logits), axis=1, keepdims=True))
        # removing the sum of each exponential
        # in self.log_softmax there's the cross-entropy score for each class for each batches (n, c)
        self.log_softmax = stabilized_logits - log_sum_exp
        # taking the number of batches
        n = y_true.shape[0]
        return self.log_softmax[np.arange(n), y_true]

    def backward(self, y_true: np.ndarray, logits: np.ndarray) -> np.ndarray:
        """
        Compute the gradient of the loss with respect to the logits.
        The gradient is computed as the softmax of the logits minus the one-hot encoded true labels.

        :return: np.ndarray
            The gradient of the loss with respect to the logits.
        """
        n, C = self.log_softmax.shape
        # we remove the log by taking the exponential
        grad = np.exp(self.log_softmax)
        # we remove the one hot encoding
        grad[np.arange(n), self.y_true] -= 1
        return grad


class Sequential:
    def __init__(self, *modules) -> None:
        """
        Initialize the Sequential class with a list of modules.
        This class is designed to handle a sequence of modules (layers) in a neural network.
        Each module should implement the `forward`, `backward_update_gradient`, and
        `backward_delta` methods.
        """
        self.modules = modules
        self.forward_cache = []  # Pour stocker les inputs de chaque module

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Performs a forward pass through the sequence of modules.

        Args:
            X (np.ndarray): Input data as a NumPy array.

        Returns:
            np.ndarray: The output of the forward pass after processing through all modules.
        """
        self.forward_cache = [X]
        out = X
        for module in self.modules:
            out = module.forward(out)
            self.forward_cache.append(out)
        return out

    def backward(self, loss_gradient: np.ndarray) -> None:
        """
        Performs the backward pass through the network to compute gradients and update parameters.

        Args:
            loss_gradient (numpy.ndarray): The gradient of the loss function with respect to the 
                                            output of the network (last layer delta).

        This method iterates through the modules of the network in reverse order, propagating the 
        gradient backward. For each module:

            1. It computes the gradient of the loss with respect to the module's input using 
               `backward_delta`.
    
            2. It updates the module's gradient parameters using `backward_update_gradient`.

        The intermediate gradients are stored and passed backward through the network.
        """
        delta = loss_gradient
        for i in reversed(range(len(self.modules))):
            module = self.modules[i]
            input = self.forward_cache[i]
            module.backward_update_gradient(input, delta)
            delta = module.backward_delta(input, delta)

    def update_parameters(self, step=1e-3) -> None:
        """
        Updates the parameters of all modules within the current object that have an 
        `update_parameters` method. This method iterates through the `modules` attribute 
        and calls the `update_parameters` method of each module, if it exists.

        Args:
            step (float, optional): The step size or learning rate to be passed to the 
                `update_parameters` method of each module. Defaults to 1e-3.
        """
        for module in self.modules:
            if hasattr(module, "update_parameters"):
                module.update_parameters(step)

    def zero_grad(self) -> None:
        """
        Resets the gradients of all modules in the current object to zero.

        This method iterates through all modules contained within the object and 
        calls their `zero_grad` method if they have one.

        """
        for module in self.modules:
            if hasattr(module, "zero_grad"):
                module.zero_grad()


class Optim:
    def __init__(self, net:Sequential, loss:Loss, eps=1e-3) -> None:
        """
        Initialize the Optim class with a neural network and loss function.

        :param net: Neural network object
            The neural network to be trained.
        :param loss: Loss function object
            The loss function to be used for training.
        :param eps: float
            The learning rate for the optimizer.
        """
        self.net = net
        self.loss = loss
        self.eps = eps

    def step(self, batch_x, batch_y):
        # Forward
        out = self.net.forward(batch_x)

        # Compute loss
        loss_value = self.loss.forward(batch_y, out)

        # Backward
        grad = self.loss.backward(batch_y, out)
        self.net.zero_grad()
        self.net.backward(grad)

        # Update
        self.net.update_parameters(self.eps)

        return loss_value


class Module():
    def __init__(self) -> None:
        """
        Initialize the module
        """
        self._parameters = None
        self._gradient = None
        self.loss = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the output for a given input
        """
        raise NotImplementedError("This method should be overridden by subclasses")

    def backward_update_gradient(self, input: np.array,
                                 delta: np.array) -> None:
        """
        Compute the gradient of the loss with respect to the parameters.
        """
        raise NotImplementedError("This method should be overridden by subclasses")

    def backward_delta(self, input: np.array, delta: np.array) -> np.array:
        """
        Compute the gradient with respect to the input
        and the delta from the next layer.
        Doesn't update the gradient attribute.
        """
        raise NotImplementedError("This method should be overridden by subclasses")

    def update_parameters(self, gradient_step:float=1e-3) -> None:
        """
        Update the parameters of the module according to the gradient
        """
        raise NotImplementedError("This method should be overridden by subclasses")

    def zero_grad(self) -> None:
        """
        Reset the gradient
        """
        raise NotImplementedError("This method should be overridden by subclasses")


class LinearModule(Module):
    def __init__(self, input_size: int, output_size: int) -> None:
        """
        Initialize the module with the input and output dimensions
        with random values for the parameters.
        
        Parameters
        ------
        :param input_size: int
            the number of input features
        :param output_size: int
            the number of output features
        :param loss: loss class
            the class of the loss
        """
        assert input_size > 0, "Input size must be positive"
        assert output_size > 0, "Output size must be positive"
        self._parameters = np.random.randn(input_size, output_size)
        self._gradient = np.zeros_like(self._parameters)

    def zero_grad(self) -> None:
        """
        Reset the gradient
        """
        self._gradient = np.zeros_like(self._parameters)
        return None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the output for a given input

        Parameters
        -------
        :param X: array of shape (n, d)
            where n is the number of samples and d the number of features

        Return
        -------
        :return: array of shape (n, output_size)
            the output of the module
        """
        return X @ self._parameters

    def update_parameters(self, gradient_step:float=1e-3) -> None:
        """
        Update the parameters of the module according to the gradient

        :param gradient_step: float
            the step of the gradient descent
        """
        self._parameters = self._parameters - (gradient_step * self._gradient)
        self.zero_grad()
        return None

    def backward_update_gradient(self, input: np.array,
                                 delta: np.array) -> None:
        """
        Compute the gradient of the loss with respect to the parameters.

        Parameters
        ----------
        :param input: array of shape (n, previous_layer_size)
            the input of the previous module
        :param delta: array of shape (n, next_layer_size)
            the delta from the next layer
        """
        if isinstance(delta, np.ndarray):
            self._gradient += input.T @ delta
        else:
            raise ValueError("Delta must be a numpy array")
        return None

    def backward_delta(self, input: np.array, delta: np.array) -> np.array:
        """
        Compute the gradient with respect to the input
        and the delta from the next layer.
        Doesn't update the gradient attribute.

        Parameters
        ----------
        :param input: array of shape (n, previous_layer_size)
            the input (output of the previous module)
        :param delta: array of shape (n, next_layer_size)
            the delta_gradient from the next layer
        
        Return
        ---------
        :return: array of shape (n, previous_layer_size)
            the delta to pass to the previous layer
        """
        return delta @ self._parameters.T


class TanhModule(Module):
    def __init__(self) -> None:
        """
        Initialize the module
        """
        self._parameters = None
        self._gradient = None
        self.loss = None
    

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Compute the s for a given input

        Parameters
        -------
        :param X: array of shape (n, d)
            where n is the number of samples and d the number of features

        Return
        -------
        :return: array of shape (n, d)
            the output of the module
        """
        return np.tanh(X)

    def backward_update_gradient(self, X: np.ndarray, delta: np.ndarray) -> None:
        """
        Compute the gradient with respect to the input

        The gradient of the tanh function is 1 - tanh^2(x)

        Parameters
        -------
        :param X: array of shape (n, d)
            where n is the number of samples and d the number of features

        Return
        -------
        :return: array of shape (n, d)
            the gradient with respect to the input
        """
        return None
    
    def backward_delta(self, X: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """
        Compute the gradient with respect to the input
        and the delta from the next layer.
        Doesn't update the gradient attribute.
        
        Parameters
        ----------
        :param X: array of shape (n, d)
            where n is the number of samples and d the number of features
        :param delta: array of shape (n, d)
            the delta from the next layer
        
        Return
        -------
        :return: array of shape (n, d)
            the gradient with respect to the input
        """
        return np.array(delta * (1 - np.tanh(X) ** 2))

    def update_parameters(self, gradient_step:float=1e-3) -> None:
        """
        Update the parameters of the module according to the gradient
        In the TanHModule, there's no parameters to update.

        :param gradient_step: float
            the step of the gradient descent
        """
        # No parameters to update
        return None
    
    def zero_grad(self):
        """
        No parameters to reset
        """
        return None

def SGD(model:Sequential, loss_fn:Loss, X:np.array, y:np.array, batch_size:int=2, epochs:int=10000, lr:float=1e-2, save:str=None) -> None:
    """
    Stochastic Gradient Descent (SGD) optimization algorithm.
    
    This function performs SGD to optimize the parameters of a given model
    using a specified loss function. The dataset is shuffled at each epoch,
    and updates are performed on mini-batches of data.

    :params model: Sequential
        The model to be optimized.
    :params loss_fn: Loss
        The loss function to be used for optimization.
    :params X: np.ndarray
        The input data of shape (n_samples, n_features).
    :params y: np.ndarray
        The target data of shape (n_samples, n_outputs).
    :params batch_size: int
        The size of each mini-batch.
    :params epochs: int
        The number of epochs to train the model.
    :params lr: float
        The learning rate for the optimizer.
    :params save: str
        The directory to save the model weights at each 100 epochs.

    :return: None
    """
    optimizer = Optim(model, loss_fn, lr)
    n = X.shape[0]

    for epoch in tqdm(range(epochs), desc="Training Progress"):
        # Shuffle dataset
        indices = np.random.permutation(n)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(0, n, batch_size):
            x_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            loss = optimizer.step(x_batch, y_batch)

        if epoch % 100 == 0:
            if save is not None:
                for i in range(len(model.modules)):
                    if isinstance(model.modules[i], LinearModule):
                        model.modules._parameters = np.clip(model.modules._parameters, -1, 1)
                        with open(f"{save}/weights{i}.pickle", "wb") as f:
                            pickle.dump(model.modules._parameters, f)
            print(f"Epoch {epoch}, Loss: {loss}")
    return None


def train_Xor_Problem():
    np.random.seed(42)

    # Create some random data for regression
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])  # XOR problem
    y = np.array([[0], [1], [1], [0]])  # Target values

    # Create a neural network with 1 hidden layer (Tanh activation)
    layer1 = LinearModule(2, 3)  # input -> hidden layer (3 units)
    tanh = TanhModule()
    layer2 = LinearModule(3, 1)  # hidden -> output layer (1 unit)
    loss_fn = MSELoss()

    learning_rate = 0.01
    epochs = 10000

    for epoch in range(epochs):
        # Forward pass
        hidden = layer1.forward(X)
        activated_hidden = tanh.forward(hidden)
        output = layer2.forward(activated_hidden)

        # Calculate loss
        loss = loss_fn.forward(y, output)

        # Backward pass
        grad_loss = loss_fn.backward(y, output)
        grad_output = grad_loss
        layer2.backward_update_gradient(activated_hidden, grad_output)
        delta_layer2 = layer2.backward_delta(activated_hidden, grad_output)
        delta_layer1 = tanh.backward_delta(hidden, delta_layer2)
        layer1.backward_update_gradient(X, delta_layer1)

        # Optionally print the loss every 100 epochs
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss}")

        # Update gradients
        layer2.update_parameters(gradient_step=learning_rate)
        layer1.update_parameters(gradient_step=learning_rate)


    # Final predictions after training
    final_output = layer2.forward(tanh.forward(layer1.forward(X)))
    print("Final predictions:", final_output)


def trainUSPS(layer1weight:str="USPS/weights1.pkl", layer2weight:str="USPS/weights2.pkl"):
    """
    Open the USPS data containing multiple exemples of manuscript in matrices representation.
    Train a network to select the class coresponding to the label.
    Show the weight matrices at the end of the training
    """
    X_train, Y_train = USPS.load_usps("USPS/USPS_train.txt")
    X_test, Y_test = USPS.load_usps("USPS/USPS_test.txt")
    
    print(f"dataset_train shape: {X_train.shape}") # (7291, 256) (n, pixels)
    print(f"dataset_test shape: {X_test.shape}") # (2007, 256) (n, pixels)
    # Create a neural network with 1 hidden layer (Tanh activation)
    layer1 = LinearModule(X_train.shape[1], 128)  # input -> hidden layer (128 units)
    # layer1._parameters = pickle.load(open("USPS/weights1.pickle", "rb"))
    tanh = TanhModule()
    layer2 = LinearModule(128, Y_train.shape[0])  # hidden -> output layer (10 units)

    net = Sequential(layer1, tanh, layer2)
    loss_fn = CrossEntropyLoss()
    learning_rate = 0.01
    epochs = 10000
    batch_size = 32
    SGD(net, loss_fn, X_train, Y_train, batch_size=batch_size, epochs=epochs, lr=learning_rate)
    
    USPS.show_usps(layer1._parameters[:, 0])
    USPS.show_usps(layer2._parameters[:, 0])


if __name__ == "__main__":
    # train_Xor_Problem()
    trainUSPS()