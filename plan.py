"""Independent planar waypoint optimization demo; no course starter dependencies."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = np.array([0., 0.])
GOAL = np.array([6., 0.])
OBSTACLES = np.array([[2., 0., .65], [4., 0., .75]])
MARGIN = .18
N = 41

def path_from(x):
    return np.vstack([START, x.reshape(-1,2), GOAL])

def objective(x):
    p = path_from(x)
    d = np.diff(p, axis=0)
    dd = np.diff(p, n=2, axis=0)
    return np.sum(d*d) + 12*np.sum(dd*dd)

def clearance(p):
    """Exact point-to-segment clearance for each circular obstacle."""
    a, d = p[:-1], np.diff(p,axis=0)
    den = np.maximum(np.sum(d*d, axis=1), 1e-15)
    values = []
    for cx,cy,radius in OBSTACLES:
        c = np.array([cx,cy])
        t = np.clip(np.sum((c-a)*d,axis=1)/den,0,1)
        values.extend(np.linalg.norm(a+t[:,None]*d-c,axis=1)-radius)
    return np.array(values)

def solve():
    t = np.linspace(0,1,N)
    initial = np.column_stack([6*t,1.6*np.sin(np.pi*t)])
    res = minimize(objective,initial[1:-1].ravel(),method="SLSQP",
                   constraints=[{"type":"ineq","fun":lambda x: clearance(path_from(x))-MARGIN}],
                   options={"maxiter":250,"ftol":1e-10})
    p = path_from(res.x)
    if not res.success or min(clearance(p)) < MARGIN-1e-6:
        raise RuntimeError(res.message)
    return initial,p

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=Path("results"))
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    initial,p=solve()
    np.savetxt(args.output/"path.csv",p,delimiter=",",header="x,y",comments="")
    print(f"minimum clearance {min(clearance(p)):.6f}; length {np.linalg.norm(np.diff(p,axis=0),axis=1).sum():.4f}")
    fig,ax=plt.subplots(figsize=(8,4))
    for x,y,r in OBSTACLES:
        ax.add_patch(plt.Circle((x,y),r,color="#dd6b55",alpha=.8))
        ax.add_patch(plt.Circle((x,y),r+MARGIN,fill=False,color="#dd6b55",linestyle=":"))
    ax.plot(*initial.T,"--",color=".5",label="Feasible initial path")
    ax.plot(*p.T,"o-",ms=2,color="#13779b",label="Optimized path")
    ax.set(aspect="equal",xlabel="x [m]",ylabel="y [m]",title="Waypoint optimization with segment clearance")
    ax.legend();fig.tight_layout();fig.savefig(args.output/"path.png",dpi=160)
    plt.close(fig)
if __name__=="__main__": main()
