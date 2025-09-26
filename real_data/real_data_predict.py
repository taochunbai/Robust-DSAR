#==================================================================
# version: Dec, 2024
# author: Yin Lu & Chunbai Tao, Fudan University, School of data Science
#==================================================================

import copy
import numpy as np
import model_predict as M
import time
import simulate_rate_lamb as s
import pandas as pd


def build_model(model_config):
    model = model_config.get('model', M.SAR)
    model_config_copy = copy.deepcopy(model_config)
    model_config_copy.pop('model')
    return model(**model_config_copy)

def analysis(model_config, Y, W, train_len, test_len, slide_len, trc_mode=None, trc_tau = None, topk_num=None, ana_type = '3'):
    '''
    :param model_config: refer to the configs in dsar_tyw_predict.py
    :param Y: time_series y_t, whose shape is (T, N)
    :param W: network
    :param train_len: for prediction, the length of training data
    :param test_len: for prediction, the length of test data
    :param slide_len: for prediction, the length of slide step
    :param trc_mode, trc_tau, topk_num: refer to the configs in dsar_tyw_predict.py
    :param ana_type: "1" for only estimate; "2" for only predict; "3" for estimate + predict
    :return:
           ana_type == '1': estimate_ans = np.hstack((Lambda_0,Lambda_1,Lambda_2))
           ana_type == '2': Y_pred_all, Y_test_true_all
           ana_type == '3': estimate_ans, Y_pred_all, Y_test_true_all
    '''
    model_config['p'] = Y.shape[1]
    model = build_model(model_config)
    if ana_type == '1':
        print('Estimation for the real data starts!!!!')
        Lambda_0, Lambda_1, Lambda_2 = s.Estimate(Y, W, trc_mode, trc_tau, topk_num)
        estimate_ans = np.hstack((Lambda_0,Lambda_1,Lambda_2))

        return estimate_ans

    elif ana_type == '2':
        print('Prediction for the real data starts!!!!')
        N = Y.shape[1]
        T = Y.shape[0]
        Y_pred_ls = []
        Y_test_ls = []
        slide_times = (T - (train_len + test_len)) // slide_len + 1
        print('slide_len = ', slide_len)
        print('slide_times = ', slide_times)
        for i in range(slide_times):
            Y_train = Y[(test_len * i):(test_len * i + train_len)]
            Y_test = Y[(test_len * i + train_len):((test_len * i + train_len + test_len))]
            Y_test_ls.append(Y_test)
            Lambda_0, Lambda_1, Lambda_2 = s.Estimate(Y_train, W, trc_mode, trc_tau, topk_num)
            Lhat = (Lambda_0, Lambda_1, Lambda_2)
            model.lambda_updata(Lhat)
            Y_pred = model.pred(Y_train[-1], test_len)
            Y_pred_ls.append(Y_pred)

        Y_pred_all = np.vstack(Y_pred_ls)
        Y_test_true_all = np.vstack(Y_test_ls)

        return Y_pred_all, Y_test_true_all

    elif ana_type == '3':
        print('Estimation and prediction for the real data start!!!!')
        Lambda_0, Lambda_1, Lambda_2 = s.Estimate(Y, W, trc_mode, trc_tau, topk_num)
        estimate_ans = np.hstack((Lambda_0, Lambda_1, Lambda_2))
        N = Y.shape[1]
        T = Y.shape[0]
        Y_pred_ls = []
        Y_test_ls = []
        slide_times = (T - (train_len + test_len))//slide_len + 1
        print('T',T)
        print('train_len',train_len)
        print('test_len',test_len)
        print('slide_times = ', slide_times)
        for i in range(slide_times):
            Y_train = Y[(slide_len * i):(slide_len * i + train_len)]
            Y_test = Y[(slide_len * i + train_len):((slide_len * i + train_len + test_len))]
            Y_test_ls.append(Y_test)
            Lambda_0, Lambda_1, Lambda_2 = s.Estimate(Y_train, W, trc_mode, trc_tau, topk_num)
            Lhat = (Lambda_0, Lambda_1, Lambda_2)
            model.lambda_updata(Lhat)
            Y_pred = model.pred(Y_train[-1],test_len)
            Y_pred_ls.append(Y_pred)
        Y_pred_all = np.vstack(Y_pred_ls)
        Y_test_true_all = np.vstack(Y_test_ls)

        return estimate_ans, Y_pred_all, Y_test_true_all