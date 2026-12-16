"""D2 -- second imaging task: brain-MRI age estimation on OpenBHB (CAT12 grey matter).

Self-contained 3D counterpart of the dental pipeline. The DLDL target, expectation and
spread come from :mod:`panocnn.losses.targets`, so M2/M3 here use the identical label
construction as the panoramic models (K = 201 over [0, 100] years, sigma = 2).
"""
