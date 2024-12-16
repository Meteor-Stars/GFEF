# GFEF (Global Feature Enhancing and Fusion)
Our experiments are completed based on pytorch.

# Datasets
The 92 UCR  datasets can be obtained from the link https://www.timeseriesclassification.com/.
At the same time, we have collected them in the link https://drive.google.com/drive/folders/1cs0QK9M4AHxRPCHU6eJmBbYiNuls5WBK?usp=sharing for easier downloading and use. Due to confidentiality reasons, we are currently unable to release the experimental strain gauge data related to national aircrafts. 



# Full results
we have recorded the accuracy and standard deviation of each method on each dataset as training logs in
the folder of training_log_full_results. Since accuracy and F1 score typically follow the same trend, and to present the data more clearly, we only displayed the accuracy metric for each dataset.


# Reproducing paper results
Each dataset should be placed in the folder of data/UCR. Then, you can reproduce the paper results by modifying experiments_setting_dict in Main_UCR_TSC.py script, including traditional local feature based TSC experiments, global featuring enhancing and fusion TSC experiments, and various ablation studies.

The code details for experiments of Strain Gauge Status Recognition is shown in Main_Aircraft_SGS_Recognition.py. 

# Twelve expert global features
Experts possess extensive business knowledge and experience. Based on this, they transform strain gauge time series into twelve statistical features (global features) to extract the characteristics of the strain gauge data, such as the degree of bending, thereby helping further represent the strain gauge series and benefiting strain gauge states recognition. 

The code of constructing the twelve expert global features for strain gauge TS data is shwon in Data_process/Expertise12GlobalFeatures.py.



  


