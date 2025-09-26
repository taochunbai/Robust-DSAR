# Code for the paper: Robust estimation for dynamic spatial autoregression models with nearly optimal rates

This repository contains the source code for the simulations and real data analysis presented in the paper "Lu, Y., Tao, C., Wang, D., Uddin, G. S., Wu, L., & Zhu, X. (2025). Robust estimation for dynamic spatial autoregression models with nearly optimal rates. Journal of Econometrics, 251, 106065."

## Directory Structure

The repository is organized into two main folders:

-   `simulations/`: Contains the code for the simulation studies.
-   `real_data/`: Contains the code for the real data analysis.

---

## File Descriptions

### 1. `simulations`

This folder contains the code to reproduce the simulation results.

-   `element2_cyw_dsar_rate_lamb_cv.py`: **Main script for simulations.** Execute this file to run the constrained Yule-Walker estimation proposed in our paper. You can modify the `tau` and `mode` parameters within this script to run and compare with the competing methods discussed.
-   `simulate_rate_lamb.py`: **Core functions library.** This file implements the estimation algorithms for our proposed method and the competing methods. For detailed explanations of the parameters `trc_mode` and `trc_tau` used for different methods, please refer to the `Estimate` function herein.
-   `model.py`: Defines the Python `class` for the DSAR model structure.

### 2. `real_data`

This folder contains the code for the real data application.

-   `dsar_tyw_predict.py`: **Main script for real data analysis.** Execute this script to obtain the results for the real data section of the paper.
-   `model_predict.py`: Defines the DSAR model `class` used for prediction.
-   `real_data_predict.py`: Implements the detailed workflow for estimation and prediction on the provided data.
-   `simulate_rate_lamb.py`: Contains the implementation details for the truncation and constrained estimation procedures.
-   `data/`: **Data directory.** The original dataset is confidential and cannot be shared. However, a sample simulated dataset is provided in this folder to ensure the code is runnable and to demonstrate its functionality.
---

## How to Run

### Prerequisites

Please ensure you have the following libraries installed:
- Python 3.x
- numPy
- pandas
- multiprocessing

### Execution

1.  **To run the simulation study:**
    ```bash
    python simulations/element2_cyw_dsar_rate_lamb_cv.py
    ```

2.  **To run the real data analysis:**
    ```bash
    python real_data/dsar_tyw_predict.py
    ```

### Output

All results and generated files will be saved in the `simulate/work_dirs/` or `real_data/work_dirs/` directory.