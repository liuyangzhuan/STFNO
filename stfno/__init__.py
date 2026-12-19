# Sparsified Time-dependent PDEs FNO (STFNO) Copyright (c) 2025, The Regents of 
# the University of California, through Lawrence Berkeley National Laboratory 
# (subject to receipt of any required approvals from the U.S.Dept. of Energy).  
# All rights reserved.
#
# If you have questions about your rights to use or distribute this software,
# please contact Berkeley Lab's Intellectual Property Office at IPO@lbl.gov.
#
# NOTICE. This Software was developed under funding from the U.S. Department
# of Energy and the U.S. Government consequently retains certain rights.
# As such, the U.S. Government has been granted for itself and others acting
# on its behalf a paid-up, nonexclusive, irrevocable, worldwide license in
# the Software to reproduce, distribute copies to the public, prepare
# derivative works, and perform publicly and display publicly, and to permit
# other to do so.

try:
    from .qtt import QTTWeight
    from .fourier_transform_2d_layer_factorized import FactorizedSpectralConv2d
    from .fourier_transform_3d_layer_factorized import FactorizedSpectralConv3d
    from .dense_operator_2d import DenseOperator2d, QTTOperator2d, DenseOrQTT2DOperator
    from .dense_operator_3d import DenseOperator3d, QTTOperator3d, DenseOrQTT3DOperator
    from .stfno_2d_swe import STFNO2d_SWE
except ImportError:
    # Optional tensor-compression dependencies (tltorch / opt_einsum) not installed.
    pass