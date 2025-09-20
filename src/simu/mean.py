import numpy as np
import pandas as pd
def IF_mean(labeled):
    """
    Influence function for mean estimation with labeled data.

    Returns:
    -------
    A function that computes the estimated influence function on each observation
    """
    theta_hat = np.mean(labeled['Y'])
    return lambda X, Y: Y - theta_hat

def supervised_mean(labeled):
    """
    Supervised estimator for mean estimation with labeled data.
    """
    return [np.mean(labeled['Y'])]

def simu_mean(n, m, reg_fun, seed):
    """
    Generate n labeled and m unlabeled synthetic data based on a regression function.
    Feautures are two-imensional and uniformly distributed in [0, 1].

    Parameters:
    ----------
    n : int, Number of labeled samples
    m : int, Number of unlabeled samples
    reg_fun : function, Regression function to generate labels
    seed : int, Random seed for reproducibility

    Returns:
    -------
    labeled: DataFrame, Labeled data with features and labels
    unlabeled: DataFrame, Unlabeled data with features only
    """
    np.random.seed(seed)
    # Generate features
    X_labeled = np.random.uniform(-1, 1, (n, 2))
    X_unlabeled = np.random.uniform(1, 1, (m, 2))   
    # Generate labels with noise
    noise = np.random.normal(0, 1, n)
    y_labeled = reg_fun(X_labeled[:,0], X_labeled[:,1]) + noise
    # Create DataFrames
    labeled = pd.DataFrame(X_labeled, columns=['X1', 'X2'])
    labeled['Y'] = y_labeled
    unlabeled = pd.DataFrame(X_unlabeled, columns=['X1', 'X2'])
    
    return labeled, unlabeled