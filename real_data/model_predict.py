#==================================================================
# version: Dec, 2024
# author: Chunbai Tao, Fudan University, School of data Science
#==================================================================

import numpy as np

class SAR:
    def __init__(self,
                 p,
                 lambda_range=0.6,
                 sigma_range=(0.5, 1.5),
                 noise_config=dict(func=np.random.normal),
                 same_data_flag=True):

        self.p = p
        #assert p == int(p ** 0.5) ** 2, 'error for p value'
        self.p_sqrt = int(p ** 0.5)
        self.lambda_range = lambda_range
        self.sigma_range = sigma_range
        self.noise_func = noise_config.get('func', np.random.normal)
        if 'func' in noise_config.keys():
            noise_config.pop('func')
        self.noise_config = noise_config
        self.parameters_init()
        self.same_data_flag = same_data_flag
        self.generate_count = 0  # use as seed in order to generating the same data

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_updata(self, Lambda):

        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda
        # self.Lambda_0 = np.clip(Lambda_0, -self.lambda_range, self.lambda_range)
        # self.Lambda_1 = np.clip(Lambda_1, -self.lambda_range, self.lambda_range)
        # self.Lambda_2 = np.clip(Lambda_2, -self.lambda_range, self.lambda_range)

    def pred_one(self, y):
        return (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    self.Lambda_1 + self.Lambda_2 @ self.W) @ y

    def pred(self, y, pred_len=5):
        #print('y',y.shape)
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)

    def parameters_init(self):
        np.random.seed(114514)
        lam = [np.random.uniform(-self.lambda_range, self.lambda_range) for i in range(3 * self.p)]
        self.Lambda_0 = np.diag(lam[0:self.p])
        self.Lambda_1 = np.diag(lam[self.p:2 * self.p])
        self.Lambda_2 = np.diag(lam[2 * self.p:3 * self.p])
        w_ = np.eye(self.p_sqrt, k=-2) + np.eye(self.p_sqrt, k=-1) + np.eye(self.p_sqrt, k=1) + np.eye(self.p_sqrt,
                                                                                                       k=2) + \
             np.eye(self.p_sqrt, k=-4) + np.eye(self.p_sqrt, k=-3) + np.eye(self.p_sqrt, k=3) + np.eye(self.p_sqrt, k=4)
        w_ = w_ / w_.sum(axis=0)
        self.W = np.zeros((self.p, self.p))
        for i in range(self.p_sqrt):
            self.W[i * self.p_sqrt:(i + 1) * self.p_sqrt, i * self.p_sqrt:(i + 1) * self.p_sqrt] = w_
        self.Sigma = np.array([np.random.uniform(*self.sigma_range) for i in range(self.p)])

    def update_noise_config(self, noise_config):
        self.noise_func = noise_config.get('func', np.random.normal)
        noise_config.pop('func')
        self.noise_config = noise_config

    def generate_noise(self):
        return self.noise_func(size=self.p, **self.noise_config)

    def generate_one(self, y):
        epsilon = self.generate_noise() * self.Sigma
        return (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    (self.Lambda_1 + self.Lambda_2 @ self.W) @ y + epsilon)

    def generate(self, n):
        if self.same_data_flag is True:
            np.random.seed(114514 + self.generate_count)
        self.generate_count += 1
        y = np.array([np.random.uniform(-7, 7) for i in range(self.p)])
        out = []
        for i in range(100):
            y = self.generate_one(y)
        for i in range(n):
            y = self.generate_one(y)
            out.append(y)
        return np.stack(out)


class DSARI:
    def __init__(self,
                 p,
                 lambda_range=0.6,
                 sigma_range=(0.5, 1.5),
                 noise_config=dict(func=np.random.normal),
                 same_data_flag=True):

        self.p = p
        #assert p == int(p ** 0.5) ** 2, 'error for p value'
        self.p_sqrt = int(p ** 0.5)
        self.lambda_range = lambda_range
        self.sigma_range = sigma_range
        self.noise_func = noise_config.get('func', np.random.normal)
        if 'func' in noise_config.keys():
            noise_config.pop('func')
        self.noise_config = noise_config
        self.parameters_init()
        self.same_data_flag = same_data_flag
        self.generate_count = 0  # use as seed in order to generating the same data

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_updata(self, Lambda):

        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda
        # self.Lambda_0 = np.clip(Lambda_0, -self.lambda_range, self.lambda_range)
        # self.Lambda_1 = np.clip(Lambda_1, -self.lambda_range, self.lambda_range)
        # self.Lambda_2 = np.clip(Lambda_2, -self.lambda_range, self.lambda_range)

    def pred_one(self, y):
        try:
            x = np.linalg.inv(np.identity(self.p) - self.W @ self.Lambda_0)
            print("OK!")
        except Exception as e:
            print("The matrix is singular. Using pseudoinverse to solve.")
            x = np.linalg.pinv(np.identity(self.p) - self.W @ self.Lambda_0 +1e-4 * np.identity(self.p))
            print("The solution using pseudoinverse is x")
        return x @ (self.Lambda_1 + self.W @ self.Lambda_2) @ y

    def pred(self, y, pred_len=5):
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)

    def parameters_init(self):
        np.random.seed(114514)
        lam = [np.random.uniform(-self.lambda_range, self.lambda_range) for i in range(3 * self.p)]
        self.Lambda_0 = np.diag(lam[0:self.p])
        self.Lambda_1 = np.diag(lam[self.p:2 * self.p])
        self.Lambda_2 = np.diag(lam[2 * self.p:3 * self.p])
        w_ = np.eye(self.p_sqrt, k=-2) + np.eye(self.p_sqrt, k=-1) + np.eye(self.p_sqrt, k=1) + np.eye(self.p_sqrt,
                                                                                                       k=2) + \
             np.eye(self.p_sqrt, k=-4) + np.eye(self.p_sqrt, k=-3) + np.eye(self.p_sqrt, k=3) + np.eye(self.p_sqrt, k=4)
        w_ = w_ / w_.sum(axis=0)
        self.W = np.zeros((self.p, self.p))
        for i in range(self.p_sqrt):
            self.W[i * self.p_sqrt:(i + 1) * self.p_sqrt, i * self.p_sqrt:(i + 1) * self.p_sqrt] = w_
        self.Sigma = np.array([np.random.uniform(*self.sigma_range) for i in range(self.p)])

    def update_noise_config(self, noise_config):
        self.noise_func = noise_config.get('func', np.random.normal)
        noise_config.pop('func')
        self.noise_config = noise_config

    def generate_noise(self):
        return self.noise_func(size=self.p, **self.noise_config)

    def generate_one(self, y):
        epsilon = self.generate_noise() * self.Sigma
        return (np.linalg.inv(np.identity(self.p) - self.W @ self.Lambda_0)) @ (
                    (self.Lambda_1 + self.W @ self.Lambda_2) @ y + epsilon)

    def generate(self, n):
        if self.same_data_flag is True:
            np.random.seed(114514 + self.generate_count)
        self.generate_count += 1
        y = np.array([np.random.uniform(-7, 7) for i in range(self.p)])
        out = []
        for i in range(100):
            y = self.generate_one(y)
        for i in range(n):
            y = self.generate_one(y)
            out.append(y)
        return np.stack(out)


class Sparse_SAR:
    def __init__(self,
                 p,
                 sparse_rate=0.7,
                 lambda_range=0.6,
                 sigma_range=(0.5, 1.5),
                 noise_config=dict(func=np.random.normal),
                 same_data_flag=True
                 ):

        self.p = p
        #assert p == int(p ** 0.5) ** 2, 'error for p value'
        self.p_sqrt = int(p ** 0.5)
        self.lambda_range = lambda_range
        self.sigma_range = sigma_range
        self.noise_func = noise_config.get('func', np.random.normal)
        if 'func' in noise_config.keys():
            noise_config.pop('func')
        self.noise_config = noise_config
        self.parameters_init()
        self.lambda_mask(sparse_rate)
        self.same_data_flag = same_data_flag
        self.generate_count = 0  # use as seed in order to generating the same data

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_mask(self, sparse_rate):
        p = 1 - sparse_rate
        mask = np.diag(np.random.binomial(1, p, self.p))
        self.Lambda_0 = mask * self.Lambda_0
        mask = np.diag(np.random.binomial(1, p, self.p))
        self.Lambda_1 = mask * self.Lambda_1
        mask = np.diag(np.random.binomial(1, p, self.p))
        self.Lambda_1 = mask * self.Lambda_1

    def lambda_updata(self, Lambda):
        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda
        #self.Lambda_0 = np.clip(Lambda_0, -self.lambda_range, self.lambda_range)
        #self.Lambda_1 = np.clip(Lambda_1, -self.lambda_range, self.lambda_range)
        #self.Lambda_2 = np.clip(Lambda_2, -self.lambda_range, self.lambda_range)

    def pred_one(self, y):
        return (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    self.Lambda_1 + self.Lambda_2 @ self.W) @ y

    def pred(self, y, pred_len=5):
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)

    def parameters_init(self):
        np.random.seed(114514)
        lam = [np.random.uniform(-self.lambda_range, self.lambda_range) for i in range(3 * self.p)]
        self.Lambda_0 = np.diag(lam[0:self.p])
        self.Lambda_1 = np.diag(lam[self.p:2 * self.p])
        self.Lambda_2 = np.diag(lam[2 * self.p:3 * self.p])
        w_ = np.eye(self.p_sqrt, k=-2) + np.eye(self.p_sqrt, k=-1) + np.eye(self.p_sqrt, k=1) + np.eye(self.p_sqrt,
                                                                                                       k=2) + \
             np.eye(self.p_sqrt, k=-4) + np.eye(self.p_sqrt, k=-3) + np.eye(self.p_sqrt, k=3) + np.eye(self.p_sqrt, k=4)
        w_ = w_ / w_.sum(axis=0)
        self.W = np.zeros((self.p, self.p))
        for i in range(self.p_sqrt):
            self.W[i * self.p_sqrt:(i + 1) * self.p_sqrt, i * self.p_sqrt:(i + 1) * self.p_sqrt] = w_
        self.Sigma = np.array([np.random.uniform(*self.sigma_range) for i in range(self.p)])

    def update_noise_config(self, noise_config):
        self.noise_func = noise_config.get('func', np.random.normal)
        noise_config.pop('func')
        self.noise_config = noise_config

    def generate_noise(self):
        return self.noise_func(size=self.p, **self.noise_config)

    def generate_one(self, y):
        epsilon = self.generate_noise() * self.Sigma
        return (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    (self.Lambda_1 + self.Lambda_2 @ self.W) @ y + epsilon)

    def generate(self, n):
        if self.same_data_flag is True:
            np.random.seed(114514 + self.generate_count)
        self.generate_count += 1
        y = np.array([np.random.uniform(-7, 7) for i in range(self.p)])
        out = []
        for i in range(100):
            y = self.generate_one(y)
        for i in range(n):
            y = self.generate_one(y)
            out.append(y)
        return np.stack(out)


class Sparse_DSARI:
    def __init__(self,
                 p,
                 sparse_rate=0.7,
                 lambda_range=0.6,
                 sigma_range=(0.5, 1.5),
                 noise_config=dict(func=np.random.normal),
                 same_data_flag=True):

        self.p = p
        #assert p == int(p ** 0.5) ** 2, 'error for p value'
        self.p_sqrt = int(p ** 0.5)
        self.lambda_range = lambda_range
        self.sigma_range = sigma_range
        self.noise_func = noise_config.get('func', np.random.normal)
        if 'func' in noise_config.keys():
            noise_config.pop('func')
        self.noise_config = noise_config
        self.parameters_init()
        self.lambda_mask(sparse_rate)
        self.same_data_flag = same_data_flag
        self.generate_count = 0  # use as seed in order to generating the same data

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_updata(self, Lambda):

        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda
        # self.Lambda_0 = np.clip(Lambda_0, -self.lambda_range, self.lambda_range)
        # self.Lambda_1 = np.clip(Lambda_1, -self.lambda_range, self.lambda_range)
        # self.Lambda_2 = np.clip(Lambda_2, -self.lambda_range, self.lambda_range)

    def lambda_mask(self, sparse_rate):
        p = 1 - sparse_rate
        mask = np.diag(np.random.binomial(1, p, self.p))
        self.Lambda_0 = mask * self.Lambda_0
        mask = np.diag(np.random.binomial(1, p, self.p))
        self.Lambda_1 = mask * self.Lambda_1
        mask = np.diag(np.random.binomial(1, p, self.p))
        self.Lambda_1 = mask * self.Lambda_1

    def pred_one(self, y):
        return (np.linalg.inv(np.identity(self.p) - self.W @ self.Lambda_0)) @ (
                    self.Lambda_1 + self.W @ self.Lambda_2) @ y

    def pred(self, y, pred_len=5):
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)

    def parameters_init(self):
        np.random.seed(114514)
        lam = [np.random.uniform(-self.lambda_range, self.lambda_range) for i in range(3 * self.p)]
        self.Lambda_0 = np.diag(lam[0:self.p])
        self.Lambda_1 = np.diag(lam[self.p:2 * self.p])
        self.Lambda_2 = np.diag(lam[2 * self.p:3 * self.p])
        w_ = np.eye(self.p_sqrt, k=-2) + np.eye(self.p_sqrt, k=-1) + np.eye(self.p_sqrt, k=1) + np.eye(self.p_sqrt,
                                                                                                       k=2) + \
             np.eye(self.p_sqrt, k=-4) + np.eye(self.p_sqrt, k=-3) + np.eye(self.p_sqrt, k=3) + np.eye(self.p_sqrt, k=4)
        w_ = w_ / w_.sum(axis=0)
        self.W = np.zeros((self.p, self.p))
        for i in range(self.p_sqrt):
            self.W[i * self.p_sqrt:(i + 1) * self.p_sqrt, i * self.p_sqrt:(i + 1) * self.p_sqrt] = w_
        self.Sigma = np.array([np.random.uniform(*self.sigma_range) for i in range(self.p)])

    def update_noise_config(self, noise_config):
        self.noise_func = noise_config.get('func', np.random.normal)
        noise_config.pop('func')
        self.noise_config = noise_config

    def generate_noise(self):
        return self.noise_func(size=self.p, **self.noise_config)

    def generate_one(self, y):
        epsilon = self.generate_noise() * self.Sigma
        return (np.linalg.inv(np.identity(self.p) - self.W @ self.Lambda_0)) @ (
                    (self.Lambda_1 + self.W @ self.Lambda_2) @ y + epsilon)

    def generate(self, n):
        if self.same_data_flag is True:
            np.random.seed(114514 + self.generate_count)
        self.generate_count += 1
        y = np.array([np.random.uniform(-7, 7) for i in range(self.p)])
        out = []
        for i in range(100):
            y = self.generate_one(y)
        for i in range(n):
            y = self.generate_one(y)
            out.append(y)
        return np.stack(out)


class group_SAR:
    def __init__(self,
                 p,
                 lambda_range=0.6,
                 sigma_range=(0.5, 1.5),
                 noise_config=dict(func=np.random.normal),
                 K=3,
                 pre_paras=None):

        self.p = p
        #assert p == int(p ** 0.5) ** 2, 'error for p value'
        self.p_sqrt = int(p ** 0.5)
        self.lambda_range = lambda_range
        self.sigma_range = sigma_range
        self.noise_func = noise_config.get('func', np.random.normal)
        if 'func' in noise_config.keys():
            noise_config.pop('func')
        self.noise_config = noise_config
        self.K = K
        self.pre_paras = pre_paras
        self.parameters_init()
        self.parameters_group()

    def parameters_group(self):
        g_shuffled = np.random.choice(self.p, self.p, replace=False)
        self.groups = [[] for i in range(self.K)]

        if self.pre_paras is None:
            para = np.stack([np.diag(self.Lambda_0), np.diag(self.Lambda_1), np.diag(self.Lambda_2), ], axis=-1)
            self.pre_paras = para[g_shuffled[0:self.K], :]
        for i in range(self.p):
            g_index = np.random.choice(self.K)
            ori_index = g_shuffled[i]
            self.Lambda_0[ori_index, ori_index] = self.pre_paras[g_index, 0]
            self.Lambda_1[ori_index, ori_index] = self.pre_paras[g_index, 1]
            self.Lambda_2[ori_index, ori_index] = self.pre_paras[g_index, 2]
            self.beta[ori_index] = self.pre_paras[g_index, 3:4]
            self.groups[g_index].append(ori_index)

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_updata(self, Lambda):
        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda
        # self.Lambda_0 = np.clip(Lambda_0, -self.lambda_range, self.lambda_range)
        # self.Lambda_1 = np.clip(Lambda_1, -self.lambda_range, self.lambda_range)
        # self.Lambda_2 = np.clip(Lambda_2, -self.lambda_range, self.lambda_range)

    def pred_one(self, y):
        return (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    self.Lambda_1 + self.Lambda_2 @ self.W) @ y

    def pred(self, y, pred_len=5):
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)

    def parameters_init(self):
        lam = [np.random.uniform(-self.lambda_range, self.lambda_range) for i in range(3 * self.p)]
        self.Lambda_0 = np.diag(lam[0:self.p])
        self.Lambda_1 = np.diag(lam[self.p:2 * self.p])
        self.Lambda_2 = np.diag(lam[2 * self.p:3 * self.p])
        w_ = np.eye(self.p_sqrt, k=-2) + np.eye(self.p_sqrt, k=-1) + np.eye(self.p_sqrt, k=1) + np.eye(self.p_sqrt,
                                                                                                       k=2) + \
             np.eye(self.p_sqrt, k=-4) + np.eye(self.p_sqrt, k=-3) + np.eye(self.p_sqrt, k=3) + np.eye(self.p_sqrt, k=4)
        w_ = w_ / w_.sum(axis=0)
        self.W = np.zeros((self.p, self.p))
        for i in range(self.p_sqrt):
            self.W[i * self.p_sqrt:(i + 1) * self.p_sqrt, i * self.p_sqrt:(i + 1) * self.p_sqrt] = w_
        self.Sigma = np.array([np.random.uniform(*self.sigma_range) for i in range(self.p)])
        self.beta = np.zeros((self.p, 2))

    def update_noise_config(self, noise_config):
        self.noise_func = noise_config.get('func', np.random.normal)
        noise_config.pop('func')
        self.noise_config = noise_config

    def generate_noise(self):
        return self.noise_func(size=self.p, **self.noise_config)

    def generate_one(self, y):
        epsilon = self.generate_noise() * self.Sigma
        x = self.generate_ev()
        y = (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    (self.Lambda_1 + self.Lambda_2 @ self.W) @ y + np.sum(self.beta * x, axis=1) + epsilon)
        return x, y

    def generate_ev(self):
        return np.random.normal(size=(self.p, 2))

    def generate(self, n):
        y = np.array([np.random.uniform(-1, 1) for i in range(self.p)])
        Y = []
        X = []
        for i in range(100):
            _, y = self.generate_one(y)
        for i in range(n):
            x, y = self.generate_one(y)
            Y.append(y)
            X.append(x)
        return np.stack(Y, axis=0), np.stack(X, axis=0)


class simple_SAR:
    def __init__(self,
                 p,
                 noise_config=dict(), ):
        self.p = p
        self.noise_func = np.random.normal
        self.noise_config = noise_config
        self.Lambda_0 = np.diag(np.array([0.6] * p))
        self.Lambda_1 = np.diag(np.array([0.6] * p))
        self.Lambda_2 = np.diag(np.array([0.6] * p))
        self.W = np.zeros((self.p, self.p))
        self.Sigma = np.array([1] * p)

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_updata(self, Lambda):
        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda

    def pred_one(self, y):
        return (np.linalg.inv(np.identity(self.p) - self.Lambda_0 @ self.W)) @ (
                    self.Lambda_1 + self.Lambda_2 @ self.W) @ y

    def pred(self, y, pred_len=5):
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)


class simple_DSARI:
    def __init__(self,
                 p,
                 noise_config=dict(), ):
        self.p = p
        self.noise_func = np.random.normal
        self.noise_config = noise_config
        self.Lambda_0 = np.diag(np.array([0.6] * p))
        self.Lambda_1 = np.diag(np.array([0.6] * p))
        self.Lambda_2 = np.diag(np.array([0.6] * p))
        self.W = np.zeros((self.p, self.p))
        self.Sigma = np.array([1] * p)

    def W_update(self, W):
        p, p = W.shape
        assert p == self.p
        self.W = W

    def lambda_updata(self, Lambda):
        self.Lambda_0, self.Lambda_1, self.Lambda_2 = Lambda

    def pred_one(self, y):
        return (np.linalg.pinv(np.identity(self.p) - self.W @ self.Lambda_0 + 1e-4*np.identity(self.p))) @ (
                    self.Lambda_1 + self.W @ self.Lambda_2) @ y

    def pred(self, y, pred_len=5):
        res = []
        for i in range(pred_len):
            y = self.pred_one(y)
            res.append(y)
        return np.stack(res)


def normal_t(df, size):
    return np.random.standard_t(df=df, size=size) * ((df - 2) / df) ** 0.5


def normal_laplace(scale, size):
    return np.random.laplace(scale=scale, size=size) / (scale) / (2 ** 0.5)