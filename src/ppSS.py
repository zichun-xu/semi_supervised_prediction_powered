import numpy as np
import pandas as pd
from scipy import stats

def ppSS(labeled, unlabeled, prediction_labeled, prediction_unlabeled, est_supervised, est_IF, K, random_seed):
    """
    Construct the efficient semi-supervised estimator based on cross-fitting and ML regressor.

    Parameters
    ----------
    labeled : pd.DataFrame, DataFrame containing labeled data with features and target(labels are assumed to be in a column named 'Y')
    unlabeled : pd.DataFrame, DataFrame containing unlabeled data with features only
    prediction_labeled: np.array, Predicted labels on labeled data
    prediction_unlabeled: np.array, Predicted labels on unlabeled data
    est_supervised : function of labeled data, Returns a supervised estimator based on labeled data.
    est_IF : np.array, Estimated IF of the supervised estimator "est_supervised()" on labeled.
    K : int, Number of folds for cross-fitting.
    random_seed : int, Random seed for reproducibility.

    Returns
    -------
    np.array, The efficient semi-supervised estimator.
    np.array, The estimated variance of the efficient semi-supervised estimator.
    np.array, The supervised estimator.
    np.array, The estimated variance of the supervised estimator.
    """
    np.random.seed(random_seed)
    n = labeled.shape[0]
    m = unlabeled.shape[0]

    # Supervised estimator
    theta_hat = est_supervised(labeled)
    p = len(theta_hat)
    IF_func = est_IF(labeled)
    IF_value = IF_func(labeled.drop(columns=['Y']).to_numpy(), np.array(labeled['Y'])).reshape([n,p])
    var_hat = np.cov(IF_value.T).reshape([p,p])

    # Regression matrix
    IF_imputed_value = IF_func(pd.concat([labeled.drop(columns=['Y']), unlabeled]).to_numpy(), np.concat([prediction_labeled, prediction_unlabeled])).reshape([n+m,p])
    
    if p == 1:
        B = (IF_value.T @ (IF_imputed_value[0:n,:] - np.mean(IF_imputed_value)) / n) / (np.cov(IF_imputed_value.T))
        B.reshape([p,p])
    else: 
        B = (IF_value.T @ (IF_imputed_value[0:n,:] - np.mean(IF_imputed_value, axis=0)) / n) @ np.linalg.inv(np.cov(IF_imputed_value.T))

    # Split both labeled and unlabeled data into K folds
    labeled_folds = np.array_split(labeled.sample(frac=1, random_state=random_seed), K)
    unlabeled_folds = np.array_split(unlabeled.sample(frac=1, random_state=random_seed), K)

    # Use the other K-1 fold to: (i) estimate the IF by est_IF. (ii) fit the regression model to compute the conditional IF
    # Use the left-out fold to compute the efficient SS estimator
    augments = np.zeros([K,p])
    for k in range(K):
        # Prepare training and validation sets
        labeled_train = pd.concat([fold for i, fold in enumerate(labeled_folds) if i != k]).reset_index(drop=True)
        prediction_labeled_val = prediction_labeled[labeled_folds[k].index]
        labeled_val = labeled_folds[k].reset_index(drop=True)

        unlabeled_train = pd.concat([fold for i, fold in enumerate(unlabeled_folds) if i != k]).reset_index(drop=True)
        prediction_unlabeled_val = prediction_unlabeled[unlabeled_folds[k].index]
        unlabeled_val = unlabeled_folds[k].reset_index(drop=True)

        # Estimate the influence function on the training labeled data
        IF_func_k = est_IF(labeled_train)

        # Construct the efficient SS estimator on the validation labeled and unlabeled data
        IF_imputed_value_k = IF_func_k(pd.concat([labeled_val.drop(columns=['Y']), unlabeled_val]).to_numpy(), np.concat([prediction_labeled_val, prediction_unlabeled_val])).reshape([labeled_val.shape[0]+unlabeled_val.shape[0],p])
        augments[k,:] = B @ (np.mean(IF_imputed_value_k[0:labeled_val.shape[0],:],axis=0)-np.mean(IF_imputed_value_k,axis=0)).T

    theta_hat_ppSS = theta_hat - np.mean(augments, axis=0)
    var_hat_ppSS = var_hat - m/(n+m)* B @ np.cov(IF_imputed_value.T).reshape([p,p]) @ B.T
    return theta_hat_ppSS, var_hat_ppSS.reshape([p,p]), theta_hat, var_hat