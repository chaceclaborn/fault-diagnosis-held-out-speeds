# Fault diagnosis at held-out shaft speeds

Code for a graduate machine learning course project (COMP 6630, Auburn University, Fall 2026):
do vibration-based fault classifiers learn the fault, or the speeds and recording sessions they were
trained on? The project trains on slow shaft speeds, tests on fast ones, and compares subtracting a
healthy run-up with order-ratio features, CORAL, and healthy-baseline normalization.

## Layout

- `Project/vibration/`: feature extraction, data loading, and every study script
  (`zoo.py` held-out-speed baseline, `attempts.py` healthy run-up subtraction,
  `baselines.py` / `baselines_shm.py` comparison with existing corrections,
  `cross_machine.py` new-machine test, `fh_study.py` / `ottawa_study.py` for the other datasets).
- `Assignments/_shared/`: the from-scratch NumPy models (logistic regression, kNN, naive Bayes,
  decision tree / random forest, linear SVM, MLP). scikit-learn is used only as a reference check.

## Data

The raw data is not included. Download it into `Project/data/`:

- MAFAULDA, Machinery Fault Database (Ribeiro et al., 2017, doi:10.14209/sbrt.2017.133) into `Project/data/mafaulda/`
- Fraunhofer unbalance dataset (Mey et al., 2020, doi:10.24406/fordatis/65.2) into `Project/data/fraunhofer/`
- Ottawa bearing data under time-varying speed (Huang, 2019, doi:10.17632/v43hmbwxpm.2) into `Project/data/ottawa/`

## Requirements

Python 3 with NumPy. scikit-learn (reference check only) and Matplotlib (figures) are optional.
