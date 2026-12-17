"""Accuracy-matched work-precision study: FTCS and Douglas-Gunn ADI on coarse grids,
interpolated (tensor-product trilinear) to the 32^3 evaluation grid, single- and four-mode ICs at t=500 s.
Run on an otherwise idle machine:  python benchmarks/run_matched_accuracy.py outputs/v3_matched/matched.json
"""
import sys, os
import numpy as np,time,json
from scipy.linalg import solve_banded
a=1e-4;tend=500.0;NE=32
xe=np.linspace(0,1,NE);XE=np.stack(np.meshgrid(xe,xe,xe,indexing='ij'),-1)
modes={'single':[((1,1,1),1.0)],'four':[((1,1,1),1.0),((2,1,1),.5),((1,2,1),.5),((1,1,2),.5)]}
def field(X,Y,Z,ms,t):
    return sum(A*np.exp(-a*np.pi**2*(i*i+j*j+k*k)*t)*np.sin(i*np.pi*X)*np.sin(j*np.pi*Y)*np.sin(k*np.pi*Z) for (i,j,k),A in ms)
I=(slice(1,-1),)*3
def ftcs(T,r,n):
    for _ in range(n):
        Tn=T.copy();T[I]=Tn[I]+r*(Tn[2:,1:-1,1:-1]+Tn[:-2,1:-1,1:-1]+Tn[1:-1,2:,1:-1]+Tn[1:-1,:-2,1:-1]+Tn[1:-1,1:-1,2:]+Tn[1:-1,1:-1,:-2]-6*Tn[I])
    return T
def adi(T,r,n):
    m=T.shape[0]-2;ab=np.zeros((3,m));ab[0,1:]=-r/2;ab[1]=1+r;ab[2,:-1]=-r/2
    def lap(A,ax):
        o=np.zeros_like(A);s=[slice(1,-1)]*3;sp=list(s);sp[ax]=slice(2,None);sm=list(s);sm[ax]=slice(None,-2)
        o[I]=A[tuple(sp)]-2*A[I]+A[tuple(sm)];return o
    def sol(R,ax):
        Q=np.moveaxis(R[I],ax,0);sh=Q.shape;S=solve_banded((1,1),ab,Q.reshape(m,-1)).reshape(sh)
        o=np.zeros_like(R);o[I]=np.moveaxis(S,0,ax);return o
    for _ in range(n):
        Lx,Ly,Lz=lap(T,0),lap(T,1),lap(T,2)
        T=sol(sol(sol(T+0.5*r*Lx+r*Ly+r*Lz,0)-0.5*r*Ly,1)-0.5*r*Lz,2)
    return T
def interp_matrix(xc,xf):
    # 1D linear interpolation weights (fine x coarse); the 3D map is their tensor product
    W=np.zeros((len(xf),len(xc)))
    for a_,p in enumerate(xf):
        i=min(np.searchsorted(xc,p,side='right')-1,len(xc)-2); w=(p-xc[i])/(xc[i+1]-xc[i])
        W[a_,i]+=1-w; W[a_,i+1]+=w
    return W
out=[]
Te={k:field(XE[...,0],XE[...,1],XE[...,2],ms,tend) for k,ms in modes.items()}
for case,ms in modes.items():
  for meth,rt,fn in [('FTCS',0.15,ftcs),('ADI',0.5,adi)]:
    for N in [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,22,24,28,32]:
        x=np.linspace(0,1,N);h=x[1]-x[0];X,Y,Z=np.meshgrid(x,x,x,indexing='ij')
        W=interp_matrix(x,xe)
        dt=rt*h*h/a;n=int(np.ceil(tend/dt));r=a*(tend/n)/h/h
        ts=[]
        for rep in range(12):
            T0=field(X,Y,Z,ms,0.0);t0=time.perf_counter()
            T=fn(T0,r,n); Ti=np.einsum('ai,bj,ck,ijk->abc',W,W,W,T,optimize=True)
            ts.append(time.perf_counter()-t0)
        e=Te[case];err=100*np.linalg.norm((Ti-e)[I])/np.linalg.norm(e[I])
        out.append(dict(case=case,method=meth,N=N,steps=n,r=r,err_pct=err,time_ms=1e3*np.median(ts[2:])))
        print(case,meth,N,n,f"{err:.3f}%",f"{1e3*np.median(ts[2:]):.2f} ms")
os.makedirs(os.path.dirname(sys.argv[1]) or '.',exist_ok=True); json.dump(out,open(sys.argv[1],'w'),indent=1)
