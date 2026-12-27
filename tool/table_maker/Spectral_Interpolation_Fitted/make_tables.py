"""Interpolation tables for SPEC_INT_FITTED_TABLE_PATH

Fine cell centres are interpolated from the 12 nearest coarse cells (fewer if N < 12). The coefficients minimise the maximum error
for all waves with at least PPW coarse cells per wavelength, weighted by (cells per wavelength/PPW)**POWER so that long waves are
more accurate than short ones. Same format as the original tables: N=<number of coarse cells>.bin with 2*(N-2)*N doubles.

Usage: python3 make_tables.py [output directory]
"""
import sys
import numpy as np

PPW, POWER, NPOINT = 3.0, 6, 12
NMIN, NMAX         = 9, 32


def fit(xj, x, niter=150, nk=600, reg=1e-12):
    k  = np.linspace(0.0, 2*np.pi/PPW, nk)
    d  = xj - x
    A  = np.r_[np.cos(np.outer(k, d)), np.sin(np.outer(k, d))]
    b  = np.r_[np.ones(nk), np.zeros(nk)]
    w0 = np.minimum((2*np.pi/PPW/np.maximum(k, 1e-9))**POWER, 1e3)
    w  = np.ones(nk)
    for _ in range(niter):                 # iteratively reweighted least squares --> minimise the maximum error
        W       = np.r_[w*w0, w*w0]
        U, s, V = np.linalg.svd(A*W[:, None], full_matrices=False)
        c       = V.T @ ((s/(s*s + reg))*(U.T @ (b*W)))
        err     = w0*np.hypot(*(A @ c - b).reshape(2, -1))
        w      *= np.sqrt(err/err.max() + 1e-3)
        w      /= w.max()
    c[np.argmax(abs(c))] += 1.0 - c.sum()  # exact for constants
    return c


def table(N):
    T = np.zeros((2*(N-2), N))
    n = min(NPOINT, N)
    for i in range(2*(N-2)):
        cell    = 1 + i//2
        x       = cell + (-0.25 if i % 2 == 0 else 0.25)
        lo      = min(max(cell - n//2 + i % 2, 0), N-n)
        T[i, lo:lo+n] = fit(np.arange(lo, lo+n, dtype=float), x)
    return T


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    for N in range(NMIN, NMAX+1):
        table(N).tofile("%s/N=%d.bin" % (out, N))
