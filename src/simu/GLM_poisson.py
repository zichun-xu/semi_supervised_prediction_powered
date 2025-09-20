import numpy as np
import pandas as pd
import statsmodels.api as sm
def IF_GLM_poisson(labeled):
    """"
    Influence function for GLM with Poisson link
    
    Returns:
    -------
    A function that computes the influence function on observations of labeled data
    """

    # Obtain the parameter estimates from Poisson GLM
    X = labeled.drop(columns=['Y'])
    Y = labeled['Y']
    poisson_model = sm.GLM(Y, X, family=sm.families.Poisson()).fit()
    params = poisson_model.params
    
    # Obtain the derivative matrix of Poission GLM
    X_mat = X.to_numpy()
    mu = np.exp(X_mat @ params.T)
    D = np.linalg.inv(X_mat.T@ np.diag(mu) @X_mat/len(Y))
    return lambda X,Y: np.diag(Y - np.exp(X @ params.T)) @ X @ D

def supervised_GLM_poisson(labeled):
    """
    Supervised estimator for Poisson GLM estimation with labeled data.
    """
    import statsmodels.api as sm
    X = labeled.drop(columns=['Y'])
    Y = labeled['Y']
    poisson_model = sm.GLM(Y, X, family=sm.families.Poisson()).fit()
    return poisson_model.params

def simu_GLM_poisson(n, m, reg_fun, seed):
    """
    Generate n labeled and m unlabeled synthetic data based on a regression function.
    Feautures are two-imensional and uniformly distributed in [0, 1].
    Labeled data are Poisson distributed.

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
    X_unlabeled = np.random.uniform(-1, 1, (m, 2))   
    # Generate Poisson labels
    poisson_mean = reg_fun(X_labeled[:,0], X_labeled[:,1])
    y_labeled = np.random.poisson(lam=poisson_mean)
    # Create DataFrames
    labeled = pd.DataFrame(X_labeled, columns=['X1', 'X2'])
    labeled['Y'] = y_labeled
    unlabeled = pd.DataFrame(X_unlabeled, columns=['X1', 'X2'])
    
    return labeled, unlabeled