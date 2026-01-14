import numpy as np
import matplotlib.pyplot as plt

def load_usps(fn):
    """
    Load the USPS dataset from a file.
    The first line of the file is ignored, and the data is returned as a tuple of
    (features, labels). The features are a 2D numpy array and the labels are a 1D
    numpy array of integers.
    
    Parameters:
    fn (str): The filename of the USPS dataset.
    
    Returns:
    tuple: A tuple containing the features and labels.

        - features (numpy.ndarray): A 2D numpy array of shape (n_samples, n_features).
        
        - labels (numpy.ndarray): A 1D numpy array of shape (n_samples,) containing the labels.
    """
    with open(fn, "r") as f:
        f.readline()
        data = [[float(x) for x in l.split()] for l in f if len(l.split())>2]
    tmp = np.array(data)
    return tmp[:, 1:], tmp[:, 0].astype(int)


def get_usps(l, datax, datay):
    """
    Get the subset of the USPS dataset corresponding to the specified labels.
    If a single label is provided, return the features and labels for that label.
    If a list of labels is provided, return the features and labels for all those labels.

    Parameters:
    l (int or list): The label(s) to filter the dataset by.
    datax (numpy.ndarray): The feature matrix of the dataset.
    datay (numpy.ndarray): The label vector of the dataset.

    Returns:
    tuple: A tuple containing the filtered features and labels.
        features (numpy.ndarray): A 2D numpy array of shape (n_samples, n_features).
        labels (numpy.ndarray): A 1D numpy array of shape (n_samples,) containing the labels.
    """

    if not isinstance(l, list):
        resx = datax[datay == l, :]
        resy = datay[datay == l]
        return resx, resy
    tmp = list(zip(*[get_usps(i, datax, datay) for i in l]))
    tmpx, tmpy = np.vstack(tmp[0]), np.hstack(tmp[1])
    return tmpx, tmpy

def show_usps(data):
    """
    Display a single image from the USPS dataset.
    
    Parameters:
    data (numpy.ndarray): A 1D numpy array of shape (256,) representing the image.
    """
    plt.imshow(data.reshape((16, 16)), interpolation="nearest", cmap="gray")