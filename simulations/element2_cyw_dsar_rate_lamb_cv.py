#==================================================================
# version: Dec, 2024
# author: Yin Lu & Chunbai Tao, Fudan University, School of data Science
#==================================================================

import os
import time

import numpy as np
import sys
import os
current_path = os.getcwd()
sys.path.append(current_path)
import model
import simulate_rate_lamb as simulate
import pandas as pd
import time
#from ..utils import res_mae,res_mean




def main():
    rep_time = 100
    p_list = [25,100]
    n_list = [100,300]
    tau = 'rate_lamb_cv'
    mode = 'element2_dantzig'


    start = time.time()
    np.random.seed(114514)
    #print(configs)
    name=os.path.basename(__file__).split(".")[0]
    work_path = './work_dirs/'+name

    # norm - homo
    configs1 = dict(
        model_config=dict(
            model=model.Sparse_SAR,
            #work_dirs = work_path,
            lambda_range=0.6,
            sigma_range=(1, 1),
            noise_config=dict(func=np.random.normal)
        ),
        #work_dirs=work_path,
        p_list=p_list,
        n_list=n_list,
        repeat_time=rep_time,
        trc_tau=tau,
        trc_mode=mode,
    )

    # t - homo
    configs2 = dict(
        model_config=dict(
            model=model.Sparse_SAR,
            #work_dirs=work_path,
            lambda_range=0.6,
            sigma_range=(1, 1),
            noise_config=dict(func=model.normal_t, df=3, )
        ),
        #work_dirs=work_path,
        p_list=p_list,
        n_list=n_list,
        repeat_time=rep_time,
        trc_tau=tau,
        trc_mode=mode,
    )

    # norm - hete
    configs3 = dict(
        model_config=dict(
            model=model.Sparse_SAR,
            #work_dirs=work_path,
            lambda_range=0.6,
            sigma_range=(0.5, 1.5),
            noise_config=dict(func=np.random.normal)
        ),
        #work_dirs=work_path,
        p_list=p_list,
        n_list=n_list,
        repeat_time=rep_time,
        trc_tau=tau,
        trc_mode=mode,
    )

    # t - hete
    configs4 = dict(
        model_config=dict(
            model=model.Sparse_SAR,
            #work_dirs=work_path,
            lambda_range=0.6,
            sigma_range=(0.5, 1.5),
            noise_config=dict(func=model.normal_t, df=3, )
        ),
        #work_dirs=work_path,
        p_list=p_list,
        n_list=n_list,
        repeat_time=rep_time,
        trc_tau=tau,
        trc_mode=mode,
    )


    if(not os.path.exists(work_path)):
        os.makedirs(work_path)
    result1 = simulate.simulate(**configs1)
    np.save(work_path + '/result_norm_homo.npy', result1)
    end1 = time.time()
    res_df1 = simulate.record_ans(result1)
    res_df1.to_csv(work_path + '/rmse1.csv')
    print('experiment 1 finished, cost', (end1 - start) / 60, 'min')

    result2 = simulate.simulate(**configs2)
    np.save(work_path + '/result_t_homo.npy', result2)
    end2 = time.time()
    res_df2 = simulate.record_ans(result2)
    res_df2.to_csv(work_path + '/rmse2.csv')
    print('experiment 2 finished, cost', (end2 - end1) / 60, 'min')

    result3 = simulate.simulate(**configs3)
    np.save(work_path + '/result_norm_hete.npy', result3)
    end3 = time.time()
    res_df3 = simulate.record_ans(result3)
    res_df3.to_csv(work_path + '/rmse3.csv')
    print('experiment 3 finished, cost', (end3 - end2) / 60, 'min')

    result4 = simulate.simulate(**configs4)
    np.save(work_path + '/result_t_hete.npy', result4)
    end4 = time.time()
    res_df4 = simulate.record_ans(result4)
    res_df4.to_csv(work_path + '/rmse4.csv')
    print('experiment 4 finished, cost', (end4 - end3) / 60, 'min')

    res_df1_new = res_df1.T
    res_df2_new = res_df2.T
    res_df3_new = res_df3.T
    res_df4_new = res_df4.T

    df_homo = pd.concat([res_df1_new, res_df2_new]).T
    df_hete = pd.concat([res_df3_new, res_df4_new]).T
    res_df = pd.concat([df_homo, df_hete])
    res_df.to_csv(work_path + '/' + name + '_rmse_rep50-200.csv')

    end = time.time()
    print('All experiment finished, cost', (end - start) / 60, 'min')


if __name__ == '__main__':
    main()
