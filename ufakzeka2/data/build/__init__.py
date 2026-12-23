"""Data building for ufakzeka-2 pretraining.

Every stage is a pure function over records; storage, network, classifiers and the external
decontamination tool sit behind small interfaces so the stages run on synthetic rows in tests.
"""
