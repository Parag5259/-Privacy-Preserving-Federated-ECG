# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

**Dataset:** MIT-BIH Arrhythmia Database (PhysioNet)  
**Model:** 1D Convolutional Neural Network (1D-CNN)  
**Federated method:** Federated Averaging (FedAvg)  
**Clients:** Five simulated hospitals  

## Project overview
This project demonstrates a federated-learning simulation for classifying ECG heartbeat segments into five AAMI-style groups: N, S, V, F and Q. ECG recordings and expert beat annotations are downloaded from the official PhysioNet MIT-BIH Arrhythmia Database. The notebook extracts fixed-length heartbeat windows, creates IID and non-IID client partitions, trains centralized, local-only and federated baselines, and evaluates the models on held-out records.

## Repository structure
```text
MIT_BIH_Federated_ECG_Project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/README.md
├── notebooks/MIT_BIH_Federated_ECG.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── federated_learning.py
│   └── evaluation.py
└── results/README.md
```

## Run in Google Colab
1. Open `notebooks/MIT_BIH_Federated_ECG.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type** and choose GPU if available (CPU also works but may be slower).
3. Run all cells from top to bottom. The first cells install `wfdb` and download MIT-BIH records and annotations from PhysioNet.
4. At the end, the notebook exports CSV metrics and PNG figures. Download these outputs and place them in the `results/` folder before committing them to GitHub.

## Dataset
MIT-BIH Arrhythmia Database, version 1.0.0: https://physionet.org/content/mitdb/1.0.0/  
DOI: https://doi.org/10.13026/C2F305  
The notebook downloads the dataset directly; raw data are not stored in this GitHub repository. Please cite the dataset and follow its license terms.

## Experimental design
- Uses a commonly used inter-patient DS1/DS2 record split for training/validation and independent testing.
- Segments are 216 samples long (72 before and 144 after the annotated beat).
- Maps beat annotations into five AAMI-style classes: N, S, V, F and Q.
- Simulates five clients with IID and Dirichlet-based non-IID partitions.
- Compares centralized training, local-only training, FedAvg IID and FedAvg non-IID.
- Reports accuracy, macro precision, macro recall, macro F1, weighted F1, confusion matrix and one-vs-rest ROC-AUC where defined.

## Important privacy and research limitation
This is a learning simulation, not a clinically validated medical system. In FedAvg, raw client training examples remain local, but model parameters/updates are communicated to the server. This implementation does **not** provide differential privacy, secure aggregation, encryption or a formal privacy guarantee. Do not describe it as fully secure or deploy it for diagnosis.

## Results
No performance numbers are pre-filled. Run the notebook and report only the actual values produced by your experiment. Place generated CSV and PNG files in `results/`.

## References
1. Moody, G. B., & Mark, R. G. (2005). MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2F305
2. Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50. https://doi.org/10.1109/51.932724
3. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. https://proceedings.mlr.press/v54/mcmahan17a.html
