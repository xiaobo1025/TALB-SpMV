#!/usr/bin/env python3
import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix
import sys

if len(sys.argv) != 3:
    print("Usage: mm_to_csr_txt.py input.mtx output.csr.txt")
    sys.exit(1)

mtx_path = sys.argv[1]
out_path = sys.argv[2]

A = mmread(mtx_path)
A = csr_matrix(A)  # 转成 CSR

rows, cols = A.shape
rowptr = A.indptr.astype(np.int64)
colind = A.indices.astype(np.int64)
vals = A.data.astype(np.float64)

with open(out_path, "w") as f:
    f.write(f"{rows} {cols} {len(vals)}\n")
    # rowptr
    f.write(" ".join(map(str, rowptr.tolist())) + "\n")
    # colind
    f.write(" ".join(map(str, colind.tolist())) + "\n")
    # vals
    f.write(" ".join(f"{v:.17g}" for v in vals.tolist()) + "\n")

