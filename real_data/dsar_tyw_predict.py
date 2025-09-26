#==================================================================
# version: Dec, 2024
# author: Chunbai Tao, Fudan University, School of data Science
# Plz run this file for obtaining the results.
#==================================================================
import os
import numpy as np
import sys
import pandas as pd
import time

import model_predict as model
import simulate_rate_lamb as simulate
import real_data_predict

# ==============================
# Step 1: read_data
# ==============================
#sys.path.append('/home/mnt/taocb/live_data') # system path

Y = pd.read_csv('./data/Y.csv',index_col=0) # y_t data, whose shape is (T, N)
Y = Y.values
row_means = np.mean(Y, axis=0, keepdims=True) # Note the y_t need to be centered
Y = Y - row_means

W = pd.read_csv('./data/W.csv',index_col=0) # the row-normalized adjacency matrix
W= W.values

# ==============================
# Step 2: set function configs
# ==============================

configs = dict(
    model_config = dict(
        model = model.SAR,
        lambda_range = 0.6, # Note the lambda_range, sigma_range, noise_config are both for simulation,
                              # it can be ignored in the real_data_analysis
        sigma_range = (0.5, 1.5),
        noise_config = dict(func = np.random.normal)
    ),
    trc_tau = 'auto', # three options: 'auto' for naive cross validation for the truncation parameter tau
                                     # 'tau_mp' for parallel cross validation for truncation parameter tau (faster than 'auto')
                                     # 'rate_lamb_cv' is for the cases considering constraint truncated estimation, it uses cross validation for (tau, kappa)
    trc_mode = 'element2',  # For DSAR-R model: 'element2' for truncated estimation; 'element2_dantzig' for constraint truncated estimation
                            # For DSAR-I model: 'element2_i' for truncated estimation; 'element2_dantzig_i' for constraint truncated estimation
    Y=Y,
    W=W,
    topk_num=None,
    ana_type = '3',  # three opions: '1' for only estimation; '2' for only prediction; '3' for both estimation and prediction
    train_len = 50, # parameters for prediction
    test_len = 10,
    slide_len = 2
)

# ==============================
# Step 3: main function
# ==============================

def main():
    '''
    The primary function being called is 'analysis' in file 'real_data_predict.py'.
    '''
    start = time.time()
    name = os.path.basename(__file__).split(".")[0]
    work_path = './work_dirs/' + name
    if (not os.path.exists(work_path)):
        os.makedirs(work_path)
    os.chdir(work_path)

    if configs['ana_type'] == '1':
        results  = real_data_predict.analysis(**configs)
        df = pd.DataFrame(results)
        re_mat = df.values
        l0 = []
        l1 = []
        l2 = []
        p = re_mat.shape[0]
        for i in range(p):
            l0.append(re_mat[i, i])
            l1.append(re_mat[i, i + p])
            l2.append(re_mat[i, i + p + p])
        l0 = np.array(l0)
        l1 = np.array(l1)
        l2 = np.array(l2)
        ans = np.vstack((l0, l1, l2)).T
        df = pd.DataFrame(ans)
        df.to_csv('estimate.csv')

    elif configs['ana_type'] == '2':
        Y_pred, Y_true = real_data_predict.analysis(**configs)
        Y_pred_df = pd.DataFrame(Y_pred)
        Y_true_df = pd.DataFrame(Y_true)
        Y_pred_df.to_csv('predict.csv')
        Y_true_df.to_csv('true.csv')

    elif configs['ana_type'] == '3':
        results, Y_pred, Y_true = real_data_predict.analysis(**configs)
        df = pd.DataFrame(results)
        re_mat = df.values
        l0 = []
        l1 = []
        l2 = []
        p = re_mat.shape[0]
        for i in range(p):
            l0.append(re_mat[i, i])
            l1.append(re_mat[i, i + p])
            l2.append(re_mat[i, i + p + p])
        l0 = np.array(l0)
        l1 = np.array(l1)
        l2 = np.array(l2)
        ans = np.vstack((l0, l1, l2)).T
        df = pd.DataFrame(ans)
        df.to_csv('estimate.csv')

        Y_pred_df = pd.DataFrame(Y_pred)
        Y_pred_df.to_csv('predict.csv')
        Y_true_df = pd.DataFrame(Y_true)
        Y_true_df.to_csv('true.csv')
    end = time.time()
    print('Finished! cost', end - start,'s')

if __name__ == '__main__':
    main()
