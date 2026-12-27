#!/usr/bin/env python3
"""Stencil of OPT__FLAG_WAVE_ERROR = 2 (Tap2[] in src/Model_ELBDM/ELBDM_Flag_WaveError.cpp)

1. Read the evolution matrices W and V of OPT__GRAMFE_UNITARY
2. Evolve plane waves of all wavelengths and compare them with the exact solution --> error(k)
3. Find the symmetric stencil whose transfer function h(k) satisfies h >= min(error,1) with the smallest ratio h/(error+floor)
"""
import os
import numpy as np
from scipy.optimize import linprog

TABLE  = os.path.join( os.path.dirname(os.path.abspath(__file__)), '../GramFE_Unitary/gramfe_unitary.tab' )
STEP   = 0.35/0.2    # DT__FLUID relative to the reference step of the table
NSTEP  = 4           # steps per regrid interval
NTAP   = 8           # half width of the stencil (<= WAVE_ERROR_NGHOST)
FLOOR  = 5.0e-5      # errors below this value are irrelevant
CAP    = 1.0         # largest value of the transfer function


def load( path ):
    a = np.fromfile( path, '<f8' )
    n = int( a[0] )
    m = a[3+n:3+n+2*n*512].reshape( 2, n, 16, 16, 2 )
    return a[2], a[3:3+n], m[...,0] + 1j*m[...,1]


def interpolate( step, mat, x ):
    idx = np.sort( np.argsort( abs(step-x) )[:8] )
    out = sum( np.prod( [ (x-step[j])/(step[k]-step[j]) for j in idx if j != k ] )*mat[k] for k in idx )
    for _ in range(12):   out = 1.5*out - 0.5*out@out.conj().T@out   # restore unitarity
    return out


def solver_error( ncell=16*90 ):
    beta, step, (matw, matv) = load( TABLE )
    w, v = interpolate( step, matw, STEP ), interpolate( step, matv, STEP )
    lw, lv = np.zeros( (ncell,ncell), complex ), np.zeros( (ncell,ncell), complex )
    for g in range( ncell//16 ):
        i = np.arange(16) + 16*g
        lv[ np.ix_(i,i) ] = v
        i = ( i - 8 ) % ncell
        lw[ np.ix_(i,i) ] = w
    k    = 2*np.pi*np.arange( 1, ncell//2+1 )/ncell
    wave = np.exp( 1j*np.outer( np.arange(ncell), k ) )
    diff = np.linalg.matrix_power( lv@lw, NSTEP )@wave - wave*np.exp( -1j*beta*STEP*k**2*NSTEP )
    return k, np.sqrt( (abs(diff)**2).mean(0) )


def stencil( k, err ):
    t  = np.minimum( err, CAP )
    a  = np.c_[ np.ones(len(k)), 2*np.cos( np.outer( k, np.arange(1,NTAP+1) ) ) ]
    z  = t > 3*FLOOR
    r  = -( t + FLOOR )[:,None]
    ub = np.r_[ np.c_[a,r], np.c_[-a,r], np.c_[-a[z],np.zeros(z.sum())] ]
    b  = np.r_[ np.zeros(2*len(k)), -t[z] ]
    s  = linprog( np.r_[np.zeros(NTAP+1),1], ub, b, A_eq=np.r_[1,2*np.ones(NTAP),0][None], b_eq=[0], bounds=[(None,None)]*(NTAP+2) )
    h  = s.x[:NTAP+1]
    h[0] -= h[0] + 2*h[1:].sum()     # exactly zero for a constant wave function
    return h, s.x[-1]


if __name__ == '__main__':
    k, err = solver_error()
    h, ratio = stencil( k, err )
    resp = lambda p: abs( h[0] + 2*sum( h[i]*np.cos( 2*np.pi*i/p ) for i in range(1,NTAP+1) ) )
    print( 'Tap2 = {', ', '.join( '%+.6f'%x for x in h ), '}' )
    print( 'largest ratio to the solver error: %.2f'%ratio )
    print( 'cells per wavelength   solver error   transfer function' )
    for p in ( 2, 2.2, 2.4, 2.6, 2.8, 3, 3.2, 3.5, 4, 5, 6, 8, 16 ):
        print( '%20.1f   %12.1e   %17.1e'%( p, np.interp( 2*np.pi/p, k, err ), resp(p) ) )
    x = np.linspace( 2, 8, 6001 )
    for t in ( 1e-2, 3e-3, 1.5e-3, 1e-3 ):
        print( 'threshold %7.4f: a single wave is flagged below %.2f cells per wavelength'%( t, x[ np.where( resp(x) > t )[0].max() ] ) )
