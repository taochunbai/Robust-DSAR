#==================================================================
# version: Dec, 2024
# author: Yin Lu & Chunbai Tao, Fudan University, School of data Science
#==================================================================

import copy
import numpy as np
import pandas as pd

import model as M
import time
import multiprocessing as mp


def get_sigma_trc(Y, tau=None, trc_mode='element'):
    n, p = Y.shape
    Sigma_1 = np.zeros((p, p))
    Sigma_0 = np.zeros((p, p))
    if tau is not None:
        if trc_mode in ['element', 'element_dantzig']:
            Y = np.clip(Y, -tau, tau)
        elif trc_mode in ['vector', 'vector_dantzig']:
            Y_norm = tau / np.sqrt((Y * Y).sum(1))
            Y_norm[Y_norm > 1] = 1
            Y = Y * np.expand_dims(Y_norm, axis=1)
        else:
            raise ValueError('not surpport truncation mode')

    for i in range(1, n):
        Sigma_1 = Sigma_1 + Y[i:i + 1, :].T @ Y[i - 1:i, :]
        Sigma_0 = Sigma_0 + Y[i - 1:i, :].T @ Y[i - 1:i, :]
    Sigma_0 /= n - 1
    Sigma_1 /= n - 1
    return Sigma_0, Sigma_1


def Estimate_k(W, Sigma_0, Sigma_1, k=None):
    p = W.shape[0]
    E = np.identity(p)
    Lambda_0 = np.zeros((p, p))
    Lambda_1 = np.zeros((p, p))
    Lambda_2 = np.zeros((p, p))
    for i in range(p):
        w = W[i:i + 1, :].T
        e = E[:, i:i + 1]
        x = np.concatenate((Sigma_1.T @ w, Sigma_0 @ e, Sigma_0 @ w), axis=1)
        y = Sigma_1.T @ e
        if k is not None:
            k = min(p, k)
            rho = (E @ np.abs(x)).sum(axis=1)
            ind = np.argpartition(rho, -k)[-k:]
            x = x[ind]
            y = y[ind]
        l = np.linalg.pinv(x) @ y
        Lambda_0[i, i] = l[0].item()
        Lambda_1[i, i] = l[1].item()
        Lambda_2[i, i] = l[2].item()

    return Lambda_0, Lambda_1, Lambda_2


def build_model(model_config):
    model = model_config.get('model', M.SAR)
    model_config_copy = copy.deepcopy(model_config)
    model_config_copy.pop('model')
    return model(**model_config_copy)


def search_tau(Y, W, model_config=dict(model=M.SAR), valid_ratio=0.05, grid_num=20, trc_mode='element'):
    n, p = Y.shape
    model_config['p'] = p
    m = build_model(model_config)
    if trc_mode == 'element':
        tau1, tau2 = np.percentile(np.abs(Y), 50) + 1e-3, np.percentile(np.abs(Y), 100)
    elif trc_mode == 'vector':
        tau1, tau2 = np.percentile(np.sqrt((Y * Y).sum(1)), 50) + 1e-3, np.percentile(np.sqrt((Y * Y).sum(1)), 100)
    else:
        raise ValueError('not surpport truncation mode')
    print('tau1 \t%.4f\ttau2\t%.4f' % (tau1, tau2), end='\t\t')
    valid_len = int(n * valid_ratio)
    Y_train = Y[0:-valid_len]
    Y_valid = Y[-valid_len:]
    min_msfe = 5000
    min_tau = 0
    for i in range(grid_num):
        tau = tau1 + (tau2 - tau1) / (grid_num - 1) * i
        Lambda = estimate_sigma(Y_train, W, tau, trc_mode=trc_mode)
        m.lambda_updata(Lambda)
        Y_pred = m.pred(Y_train[-1], valid_len)
        msfe = (np.abs(Y_valid - Y_pred)).mean()
        if (min_msfe > msfe):
            min_tau = tau
            min_msfe = msfe
    print('find tau=%.4f \tfor ' % (min_tau), (n, p))
    return min_tau


def estimate_sigma(Y, W, trc_tau, trc_mode='element'):
    Sigma_0, Sigma_1 = get_sigma_trc(Y, trc_tau, trc_mode=trc_mode)
    Lambda_0, Lambda_1, Lambda_2 = Estimate_k(W, Sigma_0, Sigma_1)
    return Lambda_0, Lambda_1, Lambda_2


def truncation_element(Y, tau):
    return np.clip(Y, -tau, tau)


def truncation_vector(Y, tau):
    return Y / ((Y * Y).sum()) ** 0.5 * min(((Y * Y).sum()) ** 0.5, tau)


def trunc(Y, tau, type='E'):
    if type == 'N':
        return Y
    if type == 'E':
        return truncation_element(Y, tau)
    if type == 'V':
        return truncation_vector(Y, tau)
    raise TypeError('unknown truncation type, please try \'E\' or \'V\'. ')


def ADMM_lasso(A, x, b, lam=1):
    def fxz(A, x, z, b, lam):
        f = 1 / 2 * np.linalg.norm(A @ x - b, ord=2) ** 2 + lam * np.linalg.norm(z, ord=1)
        return f

    def Beta(A):
        return np.max(np.linalg.eig(A.T @ A)[0])

    def xp(z, lam, A):
        temp = np.abs(z) - lam / Beta(A)
        temp[temp < 0] = 0
        xp = np.sign(z) * temp
        return xp

    mu = np.ones((A.shape[1]))
    rho = Beta(A)
    rho_i = np.identity(A.shape[1]) * rho
    z = x
    k = 0
    F = []
    f = fxz(A, x, z, b, lam)
    # import pdb;pdb.set_trace()
    while k < 100:
        x = np.linalg.inv(A.T @ A + rho_i) @ (A.T @ b + rho * (z - mu))
        z = xp(x + mu, lam, A)
        mu = mu + x - z
        k = k + 1
        deltaf = (f - fxz(A, x, z, b, lam)) / fxz(A, x, z, b, lam)
        if np.abs(deltaf) < 1e-4:
            break
        f = fxz(A, x, z, b, lam)
        F.append(f)
    return x


def Solve_Dantzig(y, X, lam=100):
    """
    Problem: minimize L1 norm of b, satisftying L-infinity norm of (y-xb) less than t.
    """

    import cvxpy as cp
    # import pdb;pdb.set_trace()
    T, N = X.shape
    b = cp.Variable(N)
    constraints = [cp.norm_inf((y - X @ b)) <= lam * np.sqrt(np.log(N) * np.log(T) / T)]
    objective = cp.Minimize(lam * np.sqrt(np.log(N) * np.log(T) / T) * cp.norm(b, 1) + cp.norm_inf((y - X @ b)))
    # objective = cp.Minimize(cp.norm(b,1)+lam*np.sqrt(np.log(N)*np.log(T)/T)* cp.norm(y-X@b,2)) #lasso

    prob = cp.Problem(objective, )
    prob.solve()
    # import pdb;pdb.set_trace()
    return b.value


# def Solve_Lasso(y, X, lam=100):
#     """
#     Problem: minimize L1 norm of b, satisftying L-infinity norm of (y-xb) less than t.
#         MD, ADMM也不好解，直接上cvx跟它爆了
#     """
#
#     import cvxpy as cp
#     # import pdb;pdb.set_trace()
#     T, N = X.shape
#     b = cp.Variable(N)
#     objective = cp.Minimize(cp.norm(b, 1) + lam * cp.norm(y - X @ b, 2))
#
#     prob = cp.Problem(objective)
#     prob.solve()
#     # import pdb;pdb.set_trace()
#     return b.value


def huber_mu(x_sample, H=7, eps=1e-4):
    x = np.mean(x_sample, axis=0, keepdims=True)
    e = np.sum(np.clip(x_sample - x, -H, H), axis=0, keepdims=True)
    k = 0
    while (np.abs(e).max() > eps * H and k < 1000):
        k += 1
        x += e / (x_sample.shape[0])
        e = np.sum(np.clip(x_sample - x, -H, H), axis=0, keepdims=True)
    return x.squeeze()

def huber_matrix(x_sample, H=7, eps=1e-4):
    x = np.mean(x_sample, axis=0, keepdims=True)
    e = np.sum(np.clip(x_sample - x, -H, H), axis=0, keepdims=True)
    k = 0
    while (np.abs(e).max() > eps * H and k < 1000):
        k += 1
        x += e / (x_sample.shape[0])
        e = np.sum(np.clip(x_sample - x, -H, H), axis=0, keepdims=True)
    return x



def new_estimate(Y, W, tau1=20, tau2=20):
    n, p = Y.shape
    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T
    Lambda_0, Lambda_1, Lambda_2 = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X = np.zeros((p, 3))
        Z = np.zeros(p)
        for t in range(n - 1):
            X += np.stack(
                [truncation_vector(Y[t] * weight1[i, t + 1], tau1), truncation_vector(Y[t] * weight2[i, t], tau1),
                 truncation_vector(Y[t] * weight1[i, t], tau1)], axis=1)
            Z += truncation_vector(Y[t] * weight2[i, t + 1], tau2)
        X = X / (n - 1)
        Z = Z / (n - 1)
        res = np.linalg.pinv(X) @ Z
        Lambda_0[i, i] = res[0]
        Lambda_1[i, i] = res[1]
        Lambda_2[i, i] = res[2]
    return Lambda_0, Lambda_1, Lambda_2


def new_estimate2(Y, W, tau1=7, tau2=7):
    n, p = Y.shape
    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T
    Lambda_0, Lambda_1, Lambda_2 = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X = np.zeros((p, 3))
        Z = np.zeros(p)
        for t in range(n - 1):
            X += np.stack(
                [truncation_element(Y[t] * weight1[i, t + 1], tau1), truncation_element(Y[t] * weight2[i, t], tau1),
                 truncation_element(Y[t] * weight1[i, t], tau1)], axis=1)
            Z += truncation_element(Y[t] * weight2[i, t + 1], tau2)
        X = X / (n - 1)
        Z = Z / (n - 1)
        res = np.linalg.pinv(X) @ Z
        Lambda_0[i, i] = res[0]
        Lambda_1[i, i] = res[1]
        Lambda_2[i, i] = res[2]
    return Lambda_0, Lambda_1, Lambda_2


def estimate_I(Y, W):
    n, p = Y.shape
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :]
            x_1 += Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :]
            x_2 += Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :]
            z += Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :]
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)

    Z = sum(Z)
    Lambda = np.linalg.pinv(X) @ Z
    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])


def estimate_element1_I(Y, W, tau=7):
    n, p = Y.shape
    Y_t = truncation_element(Y, tau)
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += Y_t[t + 1, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_1 += Y_t[t, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_2 += Y_t[t, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            z += Y_t[t + 1, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    # import pdb;pdb.set_trace()
    Lambda = np.linalg.pinv(X) @ Z

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])


def estimate_element2_I(Y, W, tau1=7, tau2=7):
    n, p = Y.shape
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += truncation_element(Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_1 += truncation_element(Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_2 += truncation_element(Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            z += truncation_element(Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau2)
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    Lambda = np.linalg.pinv(X) @ Z

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])

def estimate_vector_I(Y,W, tau = 7):
    n, p = Y.shape
    Y_norm = tau / np.sqrt((Y * Y).sum(1))
    Y_norm[Y_norm > 1] = 1
    Y_t = Y * np.expand_dims(Y_norm, axis=1)
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += Y_t[t + 1, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_1 += Y_t[t, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_2 += Y_t[t, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            z += Y_t[t + 1, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    Lambda = np.linalg.pinv(X) @ Z

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])

def estimate_vector2_I(Y, W, tau1=7, tau2 = 7):
    n, p = Y.shape
    I = np.identity(p)
    #weight1 = W @ Y.T
    #weight2 = np.identity(p) @ Y.T
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        # X += np.stack(
        #     [truncation_vector(Y[t] * weight1[i, t + 1], tau1), truncation_vector(Y[t] * weight2[i, t], tau1),
        #      truncation_vector(Y[t] * weight1[i, t], tau1)], axis=1)
        # Z += truncation_vector(Y[t] * weight2[i, t + 1], tau2)
        for t in range(n - 1):
            x_0 += truncation_vector(Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_1 += truncation_vector(Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_2 += truncation_vector(Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            z += truncation_vector(Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau2)
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    Lambda = np.linalg.pinv(X) @ Z
    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])


def estimate_element2_dantzig_I(Y, W, tau1=7, tau2=7, lam=1):
    n, p = Y.shape
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += truncation_element(Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_1 += truncation_element(Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_2 += truncation_element(Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            z += truncation_element(Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau2)
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    #df_X = pd.DataFrame(X)
    #df_X.to_csv('X.csv')
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    #df_Z = pd.DataFrame(Z)
    #df_Z.to_csv('Z.csv')
    Lambda = np.linalg.pinv(X)@Z
    #df_L = pd.DataFrame(Lambda)
    #df_L.to_csv('L.csv')
    #print('penalty is',lam)
    Lambda = Solve_Dantzig(y=Z, X=X, lam=lam)
    #df_L = pd.DataFrame(Lambda)
    #df_L.to_csv('L_sparse.csv')

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])

def estimate_element_dantzig_I(Y, W, tau = 7, lam=1):
    n, p = Y.shape
    Y_t = truncation_element(Y, tau)
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += Y_t[t + 1, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_1 += Y_t[t, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_2 += Y_t[t, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            z += Y_t[t + 1, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    #print('penalty is', lam)
    # import pdb;pdb.set_trace()
    # Lambda = np.linalg.pinv(X) @ Z
    Lambda = Solve_Dantzig(y=Z, X=X, lam=lam)

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])


def estimate_vector_dantzig_I(Y, W, tau = 7, lam = 1):
    n, p = Y.shape
    Y_norm = tau / np.sqrt((Y * Y).sum(1))
    Y_norm[Y_norm > 1] = 1
    Y_t = Y * np.expand_dims(Y_norm, axis=1)
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        for t in range(n - 1):
            x_0 += Y_t[t + 1, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_1 += Y_t[t, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
            x_2 += Y_t[t, i] * W[:, i:i + 1] @ Y_t[t:t + 1, :]
            z += Y_t[t + 1, i] * I[:, i:i + 1] @ Y_t[t:t + 1, :]
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    Lambda = Solve_Dantzig(y=Z, X=X, lam=lam)
    #print('penalty is', lam)

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])

def estimate_vector2_dantzig_I(Y, W, tau1 =  7, tau2 = 7, lam = 1):
    n, p = Y.shape
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((p, p))
        x_1 = np.zeros((p, p))
        x_2 = np.zeros((p, p))
        z = np.zeros((p, p))
        # X += np.stack(
        #     [truncation_vector(Y[t] * weight1[i, t + 1], tau1), truncation_vector(Y[t] * weight2[i, t], tau1),
        #      truncation_vector(Y[t] * weight1[i, t], tau1)], axis=1)
        # Z += truncation_vector(Y[t] * weight2[i, t + 1], tau2)
        for t in range(n - 1):
            x_0 += truncation_vector(Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_1 += truncation_vector(Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            x_2 += truncation_vector(Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :], tau1)
            z += truncation_vector(Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :], tau2)
        x_0 = x_0 / (n - 1)
        x_1 = x_1 / (n - 1)
        x_2 = x_2 / (n - 1)
        z = z / (n - 1)
        x_0 = x_0.reshape(-1)
        x_1 = x_1.reshape(-1)
        x_2 = x_2.reshape(-1)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)
    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)
    Lambda = Solve_Dantzig(y=Z, X=X, lam=lam)
    #print('penalty is', lam)

    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])


def new_estimate2_dantzig(Y, W, tau1=7, tau2=7, lam=1):
    #print('penalty is',lam)
    n, p = Y.shape
    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T
    Lambda_0, Lambda_1, Lambda_2 = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X = np.zeros((p, 3))
        Z = np.zeros(p)
        for t_ in range(n - 1):
            X += np.stack(
                [truncation_element(Y[t_] * weight1[i, t_ + 1], tau1), truncation_element(Y[t_] * weight2[i, t_], tau1),
                 truncation_element(Y[t_] * weight1[i, t_], tau1)], axis=1)
            Z += truncation_element(Y[t_] * weight2[i, t_ + 1], tau2)
        X = X / (n - 1)
        Z = Z / (n - 1)
        # temp = np.linalg.pinv(X)@Z
        #print('y.shape', Z.shape)
        #print('X.shape', X.shape)
        res = Solve_Dantzig(y=Z, X=X, lam=lam)
        # import pdb;pdb.set_trace()
        Lambda_0[i, i] = res[0]
        Lambda_1[i, i] = res[1]
        Lambda_2[i, i] = res[2]
    return Lambda_0, Lambda_1, Lambda_2

def Estimate_k_dantzig(W, Sigma_0, Sigma_1, lam = 1, k=None):
    p = W.shape[0]
    E = np.identity(p)
    Lambda_0 = np.zeros((p, p))
    Lambda_1 = np.zeros((p, p))
    Lambda_2 = np.zeros((p, p))
    for i in range(p):
        w = W[i:i + 1, :].T
        e = E[:, i:i + 1]
        x = np.concatenate((Sigma_1.T @ w, Sigma_0 @ e, Sigma_0 @ w), axis=1)
        y = Sigma_1.T @ e
        if k is not None:
            k = min(p, k)
            rho = (E @ np.abs(x)).sum(axis=1)
            ind = np.argpartition(rho, -k)[-k:]
            x = x[ind]
            y = y[ind]
        #l = np.linalg.pinv(x) @ y
        #print('y.shape', y.shape)
        #print('x.shape', x.shape)
        y = y.flatten()
        l = Solve_Dantzig(y=y, X=x, lam=lam)
        Lambda_0[i, i] = l[0].item()
        Lambda_1[i, i] = l[1].item()
        Lambda_2[i, i] = l[2].item()

    return Lambda_0, Lambda_1, Lambda_2

def new_estimate_dantzig(Y, W, tau1=20, tau2=20, lam = 1):
    n, p = Y.shape
    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T
    Lambda_0, Lambda_1, Lambda_2 = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X = np.zeros((p, 3))
        Z = np.zeros(p)
        for t in range(n - 1):
            X += np.stack(
                [truncation_vector(Y[t] * weight1[i, t + 1], tau1), truncation_vector(Y[t] * weight2[i, t], tau1),
                 truncation_vector(Y[t] * weight1[i, t], tau1)], axis=1)
            Z += truncation_vector(Y[t] * weight2[i, t + 1], tau2)
        X = X / (n - 1)
        Z = Z / (n - 1)
        res = Solve_Dantzig(y=Z, X=X, lam=lam)
        #res = np.linalg.pinv(X) @ Z
        Lambda_0[i, i] = res[0]
        Lambda_1[i, i] = res[1]
        Lambda_2[i, i] = res[2]
    return Lambda_0, Lambda_1, Lambda_2




def huber_new_mix_estimate(Y, W, H=8):
    n, p = Y.shape
    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T
    Lambda_0, Lambda_1, Lambda_2 = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X_sample = np.zeros((n - 1, p, 3))
        Z_sample = np.zeros((n - 1, p))
        for t in range(n - 1):
            X_sample[t] = np.stack([Y[t] * weight1[i, t + 1], Y[t] * weight2[i, t], Y[t] * weight1[i, t]], axis=1)
            Z_sample[t] = Y[t] * weight2[i, t + 1]
            # X += np.stack([truncation_vector(Y[t]*weight1[i,t+1],tau1),truncation_vector(Y[t]*weight2[i,t],tau1),truncation_vector(Y[t]*weight1[i,t],tau1)],axis=1)
            # Z += truncation_vector(Y[t]*weight2[i,t+1],tau2)
        X = huber_mu(X_sample, H=H, eps=1e-4)
        Z = huber_mu(Z_sample, H=H, eps=1e-4)
        res = np.linalg.pinv(X) @ Z
        Lambda_0[i, i] = res[0]
        Lambda_1[i, i] = res[1]
        Lambda_2[i, i] = res[2]
    return Lambda_0, Lambda_1, Lambda_2


def huber_dantzig_estimate(Y, W, H, lamb):
    n, p = Y.shape
    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T
    Lambda_0, Lambda_1, Lambda_2 = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X_sample = np.zeros((n - 1, p, 3))
        Z_sample = np.zeros((n - 1, p))
        for t in range(n - 1):
            X_sample[t] = np.stack([Y[t] * weight1[i, t + 1], Y[t] * weight2[i, t], Y[t] * weight1[i, t]], axis=1)
            Z_sample[t] = Y[t] * weight2[i, t + 1]
        X = huber_mu(X_sample, H=H, eps=1e-4)
        Z = huber_mu(Z_sample, H=H, eps=1e-4)
        res = Solve_Dantzig(y=Z, X=X, lam=lamb)
        Lambda_0[i, i] = res[0]
        Lambda_1[i, i] = res[1]
        Lambda_2[i, i] = res[2]
    return Lambda_0, Lambda_1, Lambda_2


def huber_estimate_I(Y, W, H):
    n, p = Y.shape
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((n-1, p, p))
        x_1 = np.zeros((n-1, p, p))
        x_2 = np.zeros((n-1, p, p))
        z = np.zeros((n-1, p, p))
        for t in range(n - 1):
            x_0[t] = Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :] # 25*25
            x_1[t] = Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :]
            x_2[t] = Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :]
            z[t] = Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :]
        #x_0 = x_0.reshape(-1) # 625*1
        x_0 = huber_mu(x_0, H=H, eps=1e-4)
        print('x_0_1.shape', x_0.shape)
        x_0 = x_0.reshape(-1)  # 625*1
        print('x_0_2.shape', x_0.shape)
        x_1 = huber_mu(x_1, H=H, eps=1e-4)
        x_1 = x_1.reshape(-1)  # 625*1
        x_2 = huber_mu(x_2, H=H, eps=1e-4)
        x_2 = x_2.reshape(-1)  # 625*1
        z = huber_mu(z, H=H, eps=1e-4)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1) # 625*25 (N^2*N)
    print('X_0_new.shape',X_0.shape)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)


    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)

    Lambda = np.linalg.pinv(X) @ Z
    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])


def huber_dantzig_estimate_I(Y, W, H,lamb):
    n, p = Y.shape
    I = np.identity(p)
    X_0 = []
    X_1 = []
    X_2 = []
    Z = []
    for i in range(p):
        x_0 = np.zeros((n-1, p, p))
        x_1 = np.zeros((n-1, p, p))
        x_2 = np.zeros((n-1, p, p))
        z = np.zeros((n-1, p, p))
        for t in range(n - 1):
            x_0[t] = Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :] # 25*25
            x_1[t] = Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :]
            x_2[t] = Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :]
            z[t] = Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :]
        #x_0 = x_0.reshape(-1) # 625*1
        x_0 = huber_mu(x_0, H=H, eps=1e-4)
        print('x_0_1.shape', x_0.shape)
        x_0 = x_0.reshape(-1)  # 625*1
        print('x_0_2.shape', x_0.shape)
        x_1 = huber_mu(x_1, H=H, eps=1e-4)
        x_1 = x_1.reshape(-1)  # 625*1
        x_2 = huber_mu(x_2, H=H, eps=1e-4)
        x_2 = x_2.reshape(-1)  # 625*1
        z = huber_mu(z, H=H, eps=1e-4)
        z = z.reshape(-1)
        X_0.append(x_0)
        X_1.append(x_1)
        X_2.append(x_2)
        Z.append(z)

    X_0 = np.stack(X_0, axis=-1) # 625*25 (N^2*N)
    print('X_0_new.shape',X_0.shape)
    X_1 = np.stack(X_1, axis=-1)
    X_2 = np.stack(X_2, axis=-1)
    X = np.concatenate((X_0, X_1, X_2), axis=-1)


    Z = np.stack(Z, axis=-1)
    Z = np.sum(Z, axis=-1)

    Lambda = Solve_Dantzig(y=Z, X=X, lam=lamb)
    return np.diag(Lambda[0:p]), np.diag(Lambda[p:2 * p]), np.diag(Lambda[2 * p:3 * p])

def get_range(Y, W, trc_mode, **kwargs):
    if trc_mode in ['element', 'element_i','element_dantzig','element_dantzig_i']:
        tau1, tau2 = np.percentile(np.abs(Y), 50) + 1e-3, np.percentile(np.abs(Y), 95)
    elif trc_mode in ['vector', 'vector_i', 'vector_dantzig', 'vector_dantzig_i']:
        tau1, tau2 = np.percentile(np.sqrt((Y * Y).sum(1)), 50) + 1e-3, np.percentile(np.sqrt((Y * Y).sum(1)), 95)
    elif trc_mode in ['vector2', 'vector2_i', 'vector2_dantzig', 'vector2_dantzig_i', 'huber','huber_i','huber_dantzig','huber_dantzig_i']:
        tau1, tau2 = (np.percentile(np.sqrt((Y * Y).sum(1)), 50) + 1e-3), np.percentile(np.sqrt((Y * Y).sum(1)), 95)
    elif trc_mode in ['element2', 'element2_dantzig']:
        n, p = Y.shape
        weight1 = W @ Y.T
        weight2 = np.identity(p) @ Y.T
        units = []
        for i in range(p):
            for t in range(n - 1):
                units.append(np.stack([Y[t] * weight1[i, t + 1],
                                       Y[t] * weight2[i, t],
                                       Y[t] * weight1[i, t],
                                       Y[t] * weight2[i, t + 1]], axis=1))
        units = np.stack(units, axis=-1)
        tau1, tau2 = (np.percentile(np.abs(units), 50) + 1e-3), np.percentile(np.abs(units), 95)
    elif trc_mode in ['element2_i', 'element2_dantzig_i']:
        n, p = Y.shape
        I = np.identity(p)
        tau1_ls = []
        tau2_ls = []
        for i in range(p):
            for t in range(n - 1):
                element = np.vstack([Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :],
                                     Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :],
                                     Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :],
                                     Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :]]).flatten()
                element_new = element[np.nonzero(element)]
                tau1 = np.percentile(np.abs(element_new), 50)
                tau1_ls.append(tau1)
                tau2 = np.percentile(np.abs(element_new), 95)
                tau2_ls.append(tau2)

        tau1, tau2 = np.median(tau1_ls), np.median(tau2_ls)
        print( 'Get range find tau1 = ', tau1, 'find tau2 = ', tau2)
        #         units.append(np.stack([Y[t + 1, i] * W[:, i:i + 1] @ Y[t:t + 1, :],
        #                                Y[t, i] * I[:, i:i + 1] @ Y[t:t + 1, :],
        #                                Y[t, i] * W[:, i:i + 1] @ Y[t:t + 1, :],
        #                                Y[t + 1, i] * I[:, i:i + 1] @ Y[t:t + 1, :]], axis=-1))
        # units = np.stack(units, axis=-1)
        # tau1, tau2 = (np.percentile(np.abs(units), 50) + 1e-3), np.percentile(np.abs(units), 95)

    else:
        raise ValueError('not surpport truncation mode')

    return tau1, tau2


def new_search_tau(Y,
                   W,
                   valid_ratio=0.05,
                   grid_num=20,
                   trc_mode='element',
                   **kwargs):
    n, p = Y.shape
    if trc_mode[-1] == 'i':
        m = M.simple_DSARI(p)
    else:
        m = M.simple_SAR(p)
    m.W_update(W)
    tau1, tau2 = get_range(Y, W, trc_mode)
    print('tau1 \t%.4f\ttau2\t%.4f'%(tau1,tau2),end='\t\t')

    valid_len = int(n * valid_ratio)
    Y_train = Y[0:-valid_len]
    Y_valid = Y[-valid_len:]
    min_msfe = 5000
    min_tau = 0
    for i in range(grid_num):
        tau = tau1 + (tau2 - tau1) / (grid_num - 1) * i
        # Lambda = estimate_sigma(Y_train,W,tau,trc_mode = trc_mode)
        #print('search tau i',i)
        Lambda = Estimate(Y_train, W, trc_mode=trc_mode, trc_tau=tau, topk_num=None, **kwargs)
        m.lambda_updata(Lambda)
        Y_pred = []
        for k in range(valid_len):
            Y_pred.append(m.pred(Y[-valid_len - 1 + k], 1))
        Y_pred = np.concatenate(Y_pred, axis=0)
        msfe = (np.abs(Y_valid - Y_pred)).mean()
        if (min_msfe > msfe):
            min_tau = tau
            min_msfe = msfe
    # print('find tau=%.4f \tfor '%(min_tau),(n,p))

    return min_tau

def single_tau(Y,
               W,
               tau,
               valid_ratio=0.05,
               trc_mode='element',
               **kwargs):
    n, p = Y.shape
    if trc_mode[-1] == 'i':
        m = M.simple_DSARI(p)
    else:
        m = M.simple_SAR(p)
    m.W_update(W)
    valid_len = int(n * valid_ratio)
    Y_train = Y[0:-valid_len]
    Y_valid = Y[-valid_len:]
    Lambda = Estimate(Y_train, W, trc_mode=trc_mode, trc_tau=tau, topk_num=None, **kwargs)
    m.lambda_updata(Lambda)
    Y_pred = []
    for k in range(valid_len):
        Y_pred.append(m.pred(Y[-valid_len - 1 + k], 1))
    Y_pred = np.concatenate(Y_pred, axis=0)
    msfe = (np.abs(Y_valid - Y_pred)).mean()

    return msfe,tau

def search_tau_mp(Y,
                W,
                valid_ratio=0.05,
                grid_num = 20,
                trc_mode='element2_dantzig',
                num_cores = 20,
                **kwargs):
    tau1, tau2 = get_range(Y, W, trc_mode)
    tau_ls = [tau1 + (tau2 - tau1) / (grid_num - 1) * i for i in range(grid_num)]
    arg_ls = []
    for tau in tau_ls:
        # arg = dict(Y = Y, W=W, lamb = lamb, tau=tau, valid_ratio = valid_ratio)
        arg = (Y, W,  tau, valid_ratio)
        arg_ls.append(arg)
    print('multi_process!')
    pool = mp.Pool(num_cores)
    ans_ls = pool.starmap(single_tau, arg_ls)
    pool.close()
    min_msfe = 5000
    min_tau = 0
    for i in ans_ls:
        msfe = i[0]
        tau = i[1]
        if (min_msfe > msfe):
            min_tau = tau
            min_msfe = msfe
    print('find min_tau', min_tau)
    return min_tau

def search_tau_lamb(Y,
                W,
                lamb_max = 100,
                valid_ratio=0.05,
                grid_num = 20,
                trc_mode='element2_dantzig',
                **kwargs):
    n, p = Y.shape
    if trc_mode[-1] == 'i':
        m = M.simple_DSARI(p)
    else:
        m = M.simple_SAR(p)
    m.W_update(W)
    tau1, tau2 = get_range(Y, W, trc_mode)

    valid_len = int(n * valid_ratio)
    Y_train = Y[0:-valid_len]
    Y_valid = Y[-valid_len:]
    min_msfe = 5000
    min_lamb, min_tau = 0,0

    if trc_mode[-1] == 'i':
        lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / 1e10), num= grid_num, endpoint=False)
    else:
        lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / 1e4), num= grid_num, endpoint=False)
    tau_ls = [tau1 + (tau2 - tau1) / (grid_num - 1) * i for i in range(grid_num)]
    #print('type tau', type(tau_ls[0]))
    #print('type lamb', type(lamb_ls[0]))
    for lamb in lamb_ls:
        for tau in tau_ls:
            if trc_mode == 'element2_dantzig':
                Lambda = new_estimate2_dantzig(Y_train, W, tau1 = tau, tau2 = tau, lam = lamb, **kwargs)
            elif trc_mode == 'element2_dantzig_i':
                Lambda = estimate_element2_dantzig_I(Y_train, W, tau1= tau, tau2= tau, lam = lamb, **kwargs)
            else:
                raise ValueError('%s is unsupported truncation mode.' % (trc_mode))
            m.lambda_updata(Lambda)
            Y_pred = []
            for k in range(valid_len):
                Y_pred.append(m.pred(Y[-valid_len - 1 + k], 1))
            Y_pred = np.concatenate(Y_pred, axis=0)
            msfe = (np.abs(Y_valid - Y_pred)).mean()
            if (min_msfe > msfe):
                min_lamb = lamb
                min_tau = tau
                min_msfe = msfe
    #print('find lamb=%.4f, \t tau = %.4f \tfor '%(min_lamb)%(min_tau),(n,p))
    print('find lamb',min_lamb)
    print('find tau', min_tau)
    #print('find tau', min_tau)
    #print('find lamb={:.4f}, \t tau = {:.4f} \tfor {}'.format(min_lamb, min_tau, (n, p)))

    return min_tau, min_lamb

def single_tau_lamb(Y,
                W,
                lamb,
                tau,
                valid_ratio=0.05,
                trc_mode='element2_dantzig',
                **kwargs):
    n, p = Y.shape
    if trc_mode[-1] == 'i':
        m = M.simple_DSARI(p)
    else:
        m = M.simple_SAR(p)
    m.W_update(W)
    valid_len = int(n * valid_ratio)
    Y_train = Y[0:-valid_len]
    Y_valid = Y[-valid_len:]
    if trc_mode == 'element2_dantzig':
        Lambda = new_estimate2_dantzig(Y_train, W, tau1=tau, tau2=tau, lam=lamb, **kwargs)
    elif trc_mode == 'element2_dantzig_i':
        Lambda = estimate_element2_dantzig_I(Y_train, W, tau1=tau, tau2=tau, lam=lamb, **kwargs)
    else:
        raise ValueError('%s is unsupported truncation mode.' % (trc_mode))
    m.lambda_updata(Lambda)
    Y_pred = []
    for k in range(valid_len):
        Y_pred.append(m.pred(Y[-valid_len - 1 + k], 1))
    Y_pred = np.concatenate(Y_pred, axis=0)
    msfe = (np.abs(Y_valid - Y_pred)).mean()
    return msfe, lamb, tau

def search_tau_lamb_mp(Y,
                W,
                lamb_max = 100,
                valid_ratio=0.05,
                grid_num = 20,
                trc_mode='element2_dantzig',
                num_cores = 10,
                **kwargs):
    tau1, tau2 = get_range(Y, W, trc_mode)
    print('lambda_max is', lamb_max)
    #lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / grid_num), num= grid_num, endpoint=False)
    #start = 0.001
    #stop = 0.1
    #num_points = 10
    if trc_mode[-1] == 'i':
        lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max/1e10), grid_num)
    else:
        lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max/1e4), grid_num)
#     elif trc_mode == 'element2_dantzig_i':
#         lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max/1000), grid_num)
#     else:
#         raise ValueError('%s is unsupported truncation mode.' % (trc_mode))

#     if trc_mode in ['vector_dantzig', 'vector2_dantzig','element2_dantzig_i']:
#         lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / 1e10), grid_num)
#     elif trc_mode == 'element2_dantzig':
#         lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / 1e4), grid_num)
#     elif trc_mode in ['element_dantzig', 'element_dantzig_i', 'vector_dantzig_i', 'vector2_dantzig_i','huber_dantzig','huber_dantzig_i']:
#         lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / 1e5), grid_num)
    tau_ls = [tau1 + (tau2 - tau1) / (grid_num - 1) * i for i in range(grid_num)]
    arg_ls = []
    for lamb in lamb_ls:
        for tau in tau_ls:
            #arg = dict(Y = Y, W=W, lamb = lamb, tau=tau, valid_ratio = valid_ratio)
            arg = (Y, W, lamb, tau, valid_ratio)
            arg_ls.append(arg)

    pool = mp.Pool(num_cores)
    ans_ls = pool.starmap(single_tau_lamb, arg_ls)
    pool.close()
    min_msfe = 5000
    min_tau = 0
    min_lamb = 0
    for i in ans_ls:
        msfe = i[0]
        lamb = i[1]
        tau = i[2]
        if (min_msfe > msfe):
            min_lamb = lamb
            min_tau = tau
            min_msfe = msfe
    print('find min_tau, min_lamb', min_tau, min_lamb)
    return min_tau, min_lamb

def search_rate_cv_mp(Y,
                W,
                #lamb_max = 100,
                valid_ratio=0.05,
                grid_num = 20,
                trc_mode='element2_dantzig',
                num_cores = 10,
                **kwargs):
    tau1, tau2 = get_range(Y, W, trc_mode)
    #print('lambda_max is', lamb_max)
    #lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max / grid_num), num= grid_num, endpoint=False)
    #start = 0.001
    #stop = 0.1
    #num_points = 10
    # if trc_mode[-1] == 'i':
    #     lamb_ls = np.logspace(np.log10(lamb_max), np.log10(lamb_max/1e10), grid_num)
    # else:
    T = Y.shape[0]
    N = Y.shape[1]
    rate = np.log(T)*np.log(N)/(T / np.log(T))
    c_ls = [1,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1]
    lamb_ls = [ rate*c for c in c_ls]
    tau_ls = [tau1 + (tau2 - tau1) / (grid_num - 1) * i for i in range(grid_num)]
    arg_ls = []
    for lamb in lamb_ls:
        for tau in tau_ls:
            #arg = dict(Y = Y, W=W, lamb = lamb, tau=tau, valid_ratio = valid_ratio)
            arg = (Y, W, lamb, tau, valid_ratio)
            arg_ls.append(arg)

    pool = mp.Pool(num_cores)
    ans_ls = pool.starmap(single_tau_lamb, arg_ls)
    pool.close()
    min_msfe = 5000
    min_tau = 0
    min_lamb = 0
    for i in ans_ls:
        msfe = i[0]
        lamb = i[1]
        tau = i[2]
        if (min_msfe > msfe):
            min_lamb = lamb
            min_tau = tau
            min_msfe = msfe
    print('find min_tau, min_lamb', min_tau, min_lamb)
    return min_tau, min_lamb



def Estimate(Y,
             W,
             trc_mode='element',
             trc_tau=None,
             topk_num=None,
             two_stage=False,
             **kwargs):
    '''
    Main estimation part
    :return: three diagonal matrix (Lambda_0_hat, Lambda_1_hat, and Lambda_2_hat)
    '''
    if two_stage:
        #print('two_stage!')
        Lambda_0, Lambda_1, Lambda_2 = TwoStage_Estimate(Y, W, trc_mode=trc_mode, trc_tau=trc_tau, topk_num=None,
                                                         **kwargs)
    else:
        ## tau & lamb cv
        if trc_tau == 'auto': # tau cv
            trc_tau = new_search_tau(Y, W, valid_ratio=0.05, grid_num=20, trc_mode=trc_mode, **kwargs)
        elif trc_tau == 'tau_mp': # multiprocessing tau cv
            trc_tau = search_tau_mp(Y, W, valid_ratio=0.05, grid_num=20, trc_mode=trc_mode, **kwargs)
        elif trc_tau == 'rate_lamb_cv':
            trc_tau,trc_lamb = search_rate_cv_mp(Y, W, valid_ratio=0.05, grid_num=10)

        ### ET & VT (CET & CVT)
        if trc_mode in ['element', 'vector']:
            Sigma_0, Sigma_1 = get_sigma_trc(Y, trc_tau, trc_mode=trc_mode)
            Lambda_0, Lambda_1, Lambda_2 = Estimate_k(W, Sigma_0, Sigma_1, topk_num)
        elif trc_mode in ['element_dantzig', 'vector_dantzig']:
            Sigma_0, Sigma_1 = get_sigma_trc(Y, trc_tau, trc_mode=trc_mode)
            Lambda_0, Lambda_1, Lambda_2 = Estimate_k_dantzig(W, Sigma_0, Sigma_1, lam = trc_lamb)
        elif trc_mode == 'element_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_element1_I(Y, W, tau=trc_tau)
        elif trc_mode == 'element_dantzig_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_element_dantzig_I(Y, W, tau=trc_tau, lam=trc_lamb,**kwargs)
        elif trc_mode == 'vector_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_vector_I(Y,W, tau = trc_tau)
        elif trc_mode == 'vector_dantzig_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_vector_dantzig_I(Y, W, tau=trc_tau, lam=trc_lamb,**kwargs)

        ### TYW (CYW)
        elif trc_mode == 'element2':
            Lambda_0, Lambda_1, Lambda_2 = new_estimate2(Y, W, tau1=trc_tau, tau2=trc_tau)
        elif trc_mode == 'element2_dantzig':
            Lambda_0, Lambda_1, Lambda_2 = new_estimate2_dantzig(Y, W, tau1=trc_tau, tau2=trc_tau, lam = trc_lamb, **kwargs)
        elif trc_mode == 'element2_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_element2_I(Y, W, tau1=trc_tau, tau2=trc_tau)
        elif trc_mode == 'element2_dantzig_i':
            #trc_lamb = 0.001
            Lambda_0, Lambda_1, Lambda_2 = estimate_element2_dantzig_I(Y, W, tau1=trc_tau, tau2=trc_tau, lam = trc_lamb, **kwargs)

        ### NVT (CNVT)
        elif trc_mode == 'vector2':
            Lambda_0, Lambda_1, Lambda_2 = new_estimate(Y, W, tau1=trc_tau, tau2=trc_tau)
        elif trc_mode == 'vector2_dantzig':
            Lambda_0, Lambda_1, Lambda_2 = new_estimate_dantzig(Y, W, tau1=trc_tau, tau2=trc_tau, lam = trc_lamb)
        elif trc_mode == 'vector2_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_vector2_I(Y, W, tau1=trc_tau, tau2 = trc_tau)
        elif trc_mode == 'vector2_dantzig_i':
            Lambda_0, Lambda_1, Lambda_2 = estimate_vector2_dantzig_I(Y, W, tau1=trc_tau, tau2 =trc_tau, lam=trc_lamb, **kwargs)

        ### HT (CHT)
        elif trc_mode == 'huber':
            Lambda_0, Lambda_1, Lambda_2 = huber_new_mix_estimate(Y, W, H=trc_tau)
        elif trc_mode == 'huber_dantzig':
            Lambda_0, Lambda_1, Lambda_2 = huber_dantzig_estimate(Y, W, H=trc_tau, lamb = trc_lamb)
        elif trc_mode == 'huber_i':
            Lambda_0, Lambda_1, Lambda_2 = huber_estimate_I(Y, W, H = trc_tau)
        elif trc_mode == 'huber_dantzig_i':
            Lambda_0, Lambda_1, Lambda_2 = huber_dantzig_estimate_I(Y, W, H=trc_tau, lamb=trc_lamb,**kwargs)

        elif trc_mode == None:
            Sigma_0, Sigma_1 = get_sigma_trc(Y, trc_tau, trc_mode=trc_mode)
            Lambda_0, Lambda_1, Lambda_2 = Estimate_k(W, Sigma_0, Sigma_1)
        elif trc_mode == "d_i":
            Lambda_0, Lambda_1, Lambda_2 = estimate_I(Y, W)
        else:
            raise ValueError('%s is unsupported truncation mode.' % (trc_mode))

    return Lambda_0, Lambda_1, Lambda_2


def TwoStage_Estimate(Y, W,
                      trc_mode='element',
                      trc_tau=None,
                      topk_num=None,
                      lam2=1,
                      **kwargs):
    Lambda_0, Lambda_1, Lambda_2 = Estimate(Y, W, trc_mode=trc_mode, trc_tau=trc_tau, topk_num=topk_num, **kwargs)

    n, p = Y.shape
    epsilon = (Y[1:].T - Lambda_0 @ W @ Y[1:].T - Lambda_1 @ Y[0:-1].T - Lambda_2 @ W @ Y[0:-1].T)  # (p,n)

    weight1 = W @ Y.T
    weight2 = np.identity(p) @ Y.T

    Lambda_0_tilde, Lambda_1_tilde, Lambda_2_tilde = np.identity(p), np.identity(p), np.identity(p)
    for i in range(p):
        X = np.zeros((p, 3))
        Z = np.zeros(p)
        for t_ in range(n - 1):
            X += np.stack([Y[t_] * weight1[i, t_], Y[t_ + 1] * weight2[i, t_], Y[t_ + 1] * weight1[i, t_]], axis=1)
            Z += Y[t_] * weight2[i, t_] - Y[t_ + 1] * epsilon[i, t_]
        X = X / (n - 1)
        Z = Z / (n - 1)
        res = np.linalg.pinv(X) @ Z
        # res = Solve_Dantzig(y = Z,X = X,lam = lam2)
        # import pdb;pdb.set_trace()
        Lambda_0_tilde[i, i] = res[0]
        Lambda_1_tilde[i, i] = res[1]
        Lambda_2_tilde[i, i] = res[2]

    return Lambda_0_tilde, Lambda_1_tilde, Lambda_2_tilde


def simulate_single(model,
                    sample_len=500,
                    trc_mode='element',
                    trc_tau=None,
                    topk_num=None,
                    **kwargs):
    W = model.W
    Y = model.generate(sample_len)
    W_df = pd.DataFrame(W)
    Y_df = pd.DataFrame(Y)
    W_df.to_csv('W.csv')
    Y_df.to_csv('Y.csv')
    Lambda_0, Lambda_1, Lambda_2 = Estimate(Y, W, trc_mode, trc_tau, topk_num, **kwargs)
    #lam_ans = pd.DataFrame(np.hstack([Lambda_0,Lambda_1,Lambda_2]))
    #lam_ans.to_csv('lambda_hat.csv')

    res = np.stack(((model.Lambda_0 - Lambda_0).diagonal(),
                    (model.Lambda_1 - Lambda_1).diagonal(),
                    (model.Lambda_2 - Lambda_2).diagonal()))  ## shape == 3*N
    #print('res.shape',res.shape)
    return res


def simulate_times(model_config,
                   sample_len=500,
                   trc_mode='element',
                   trc_tau=None,
                   topk_num=None,
                   times=20,
                   seed=114514):
    print('simulate times!')
    np.random.seed(seed)
    res = []
    for i in range(times):
        model_config_copy = copy.deepcopy(model_config)
        error = simulate_single(model_config_copy,
                                sample_len=sample_len,
                                trc_mode=trc_mode,
                                trc_tau=trc_tau,
                                topk_num=topk_num)
        res.append(error)
    return res


def simulate(model_config,
             p_list=[25, 49, 81, 169, 324],
             n_list=[100, 200, 300, 500, 1000],
             repeat_time=15,
             trc_mode='element',
             trc_tau=None,
             func_tau=False,
             topk_num=None,
             **kwargs, ):
    res = dict()
    if func_tau:
        base = trc_tau
    for p in p_list:
        model_config['p'] = p
        #print('run simulate p!')
        for n in n_list:
            #print('run simulate n!')
            res[(p, n)] = []
            print(time.asctime(time.localtime()))
            print('simulating for ', (p, n), '.....')
            if func_tau:
                trc_tau = base * (n / np.log(p)) ** (0.25)
            model = build_model(model_config)
            #print('repeat_time', repeat_time)
            for i in range(10,repeat_time+10):
                error = simulate_single(model,
                                        sample_len=n,
                                        trc_mode=trc_mode,
                                        trc_tau=trc_tau,
                                        topk_num=topk_num,
                                        **kwargs, )
                res[(p, n)].append(error)
    print('over at', time.asctime(time.localtime()))
    return res


def record_ans(res, id_name = 'rmse', inverse = True):
    for key in res:
        res[key] = [ i**2 for i in res[key]]
        res[key] = np.mean(res[key])
    print(res)
    if inverse:
        res_df = pd.DataFrame(res,index=[id_name]).T
    else:
        res_df = pd.DataFrame(res, index=[id_name])
    return res_df
