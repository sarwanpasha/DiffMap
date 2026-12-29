"""adapters_carma.py -- CARMA (Yang et al., Nat Genet 2023) on one locus via R.

CARMA is run with its outlier-detection mode on (outlier.switch = TRUE), which is
its mechanism for discrepancies between summary statistics and reference LD.
The R command is read from DIFFMAP_RSCRIPT (e.g. 'apptainer exec ... Rscript').
"""
import os
import shlex
import shutil
import subprocess
import tempfile

import numpy as np

R_CODE = r"""
suppressMessages({library(CARMA); library(data.table)})
a <- commandArgs(TRUE)
z <- scan(a[1], quiet = TRUE); ld <- as.matrix(fread(a[2], header = FALSE))
res <- CARMA(z.list = list(z), ld.list = list(ld), lambda.list = list(if (length(a) >= 5) as.numeric(a[5]) else 1 / sqrt(length(z))),
             outlier.switch = TRUE, effect.size.prior = "Spike-slab", printing.log = FALSE,
             output.labels = tempdir())
pip <- res[[1]]$PIPs
cs <- res[[1]]$CREDIBLESET[[2]]
writeLines(format(pip, scientific = FALSE), a[3])
con <- file(a[4], "w")
if (length(cs) > 0) for (s in cs) writeLines(paste(s, collapse = ","), con)
close(con)
"""


def run_carma(z, R, n=None, lam=None):
    td = tempfile.mkdtemp(prefix="diffmap_carma_")
    try:
        script = os.path.join(td, "carma.R")
        open(script, "w").write(R_CODE.replace("CREDIBLESET", chr(96) + "Credible set" + chr(96)))
        zf, lf, pf, cf = (os.path.join(td, x) for x in ("z.txt", "ld.txt", "pip.txt", "cs.txt"))
        np.savetxt(zf, np.asarray(z, float))
        np.savetxt(lf, np.asarray(R, float), fmt="%.6g")
        cmd = shlex.split(os.environ.get("DIFFMAP_RSCRIPT", "Rscript")) + [script, zf, lf, pf, cf] + ([str(lam)] if lam is not None else [])
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=3600, cwd=td)
        pip = np.loadtxt(pf).reshape(-1)
        cs = [[int(x) - 1 for x in line.split(",") if x.strip()] for line in open(cf) if line.strip()]
        return pip, cs
    finally:
        shutil.rmtree(td, ignore_errors=True)
