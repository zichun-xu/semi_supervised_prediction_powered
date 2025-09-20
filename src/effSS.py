import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone

def effSS(labeled, unlabeled, est_supervised, est_IF, model, K, random_seed):
    """
    Construct the efficient semi-supervised estimator based on cross-fitting and ML regressor.

    Parameters
    ----------
    labeled : pd.DataFrame, DataFrame containing labeled data with features and target. (labels are assumed to be in a column named 'Y')
    unlabeled : pd.DataFrame, DataFrame containing unlabeled data with features only.
    est_supervised : function of labeled data, Returns a supervised estimator based on labeled data.
    est_IF : np.array, Estimated IF of the supervised estimator "est_supervised()" on labeled.
    model : sklearn model, A regression model with fit and predict methods.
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
    IF_func = est_IF(labeled)
    IF_val = IF_func(labeled.drop(columns=['Y']), labeled['Y'])
    p = len(theta_hat)
    var_hat = np.cov(IF_val.T).reshape([p,p])

    # Split both labeled and unlabeled data into K folds
    labeled_folds = np.array_split(labeled.sample(frac=1, random_state=random_seed).reset_index(drop=True), K)
    unlabeled_folds = np.array_split(unlabeled.sample(frac=1, random_state=random_seed).reset_index(drop=True), K)

    # Use the other K-1 fold to: (i) estimate the IF by est_IF. (ii) fit the regression model to compute the conditional IF
    # Use the left-out fold to compute the efficient SS estimator
    augments = np.zeros([K,p])
    var_augments = np.zeros([K,p,p])
    for k in range(K):
        # Prepare training and validation sets
        labeled_train = pd.concat([fold for i, fold in enumerate(labeled_folds) if i != k]).reset_index(drop=True)
        labeled_val = labeled_folds[k].reset_index(drop=True)

        unlabeled_train = pd.concat([fold for i, fold in enumerate(unlabeled_folds) if i != k]).reset_index(drop=True)
        unlabeled_val = unlabeled_folds[k].reset_index(drop=True)

        # Estimate the influence function on the training labeled data and fit the regression model
        IF_func_k = est_IF(labeled_train)
        IF_val_k = IF_func_k(labeled_train.drop(columns=['Y']), labeled_train['Y'])
        model_k = clone(model)
        model_k.fit(labeled_train.drop(columns=['Y']), IF_val_k)

        # Construct the efficient SS estimator on the validation labeled and unlabeled data
        cIF_pred = model_k.predict(labeled_val.drop(columns=['Y']))
        cIF_pred_all = model_k.predict(pd.concat([labeled_val.drop(columns=['Y']), unlabeled_val], ignore_index=True))
        augments[k,:] = np.mean(cIF_pred,axis=0)-np.mean(cIF_pred_all,axis=0)
        var_augments[k,:,:] = (m/(n+m))*np.cov(cIF_pred_all.T)

    theta_hat_effSS = theta_hat - np.mean(augments, axis=0)
    var_hat_effSS = var_hat - np.mean(var_augments, axis=0)
    return theta_hat_effSS, var_hat_effSS, theta_hat, var_hat