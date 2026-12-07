HYPOTHESIS: the main failure is a finger collision with the top of the cube during the descent, caused by the 17% larger cube leaving less lateral clearance. The policy's lateral set-point is offset by about +7 mm at the crossing height, so tightening that set-point (scaling the g2c y reading) should restore the clearance.

The policy responds strongly to the g2c y reading (+5 mm gives +13.6 mm/step of commanded y, and g2c y alone accounts for about 90% of the response to a true cube-y shift). Yet in the descent it commands only about 1 mm/step despite 7-15 mm of y offset, so the policy is holding a non-zero lateral set-point there and not chasing a transient. If so, scaling the reading by m would move the equilibrium y to roughly y_eq/m. In the hold the effect is small (+1.8 mm/step at m = 2 for a mean g2c y of 0.5 mm). Two checks before choosing m:
1. Solve, with forward passes, for the g2c y at which the original policy's commanded y is zero (y_eq) at the recorded crossing states, and compare it with the actual y. The same solve for the scaled policy should give y_eq/m.
2. Estimate the actual y response per commanded mm/step, to see whether a threefold loop gain is still stable.

```python
import numpy as np
from scipy.optimize import brentq
np.set_printoptions(linewidth=250, precision=4, suppress=True)
# --- 1. y set-point at crossing states: root of commanded y (mm/step) vs g2c y perturbation (forward passes only)
def cmd_y_at(Wt, o1, gy):
    O=o1[None].copy(); O[0,8]=gy
    act=policy_act(Wt,O); J=jac(O[0,10:17]); return (J@(0.05*act[0,:7]))[1]*1000
def y_eq(Wt, o1):
    f=lambda g: cmd_y_at(Wt,o1,g)
    gs=np.linspace(-0.04,0.04,81); fs=np.array([f(g) for g in gs])
    # root closest to actual y with sign change
    roots=[]
    for i in range(len(gs)-1):
        if fs[i]*fs[i+1]<0: roots.append(brentq(f,gs[i],gs[i+1]))
    if not roots: return np.nan
    return min(roots, key=lambda r: abs(r-o1[8]))
def W_scale_y(Wd, m):
    Wn={k:v.copy() for k,v in Wd.items()}
    mu8=NORM['obs_mean'][8]; s8=sd[8]
    Wn['W0'][:,8]=m*Wd['W0'][:,8]; Wn['b0']=Wd['b0']+Wd['W0'][:,8]*(m-1)*mu8/s8
    return Wn
print('g2c y: mean %.4f sd %.4f'%(NORM['obs_mean'][8], sd[8]))
W_m2=W_scale_y(Wo,2.0); W_m3=W_scale_y(Wo,3.0)
rows=[]
for e in range(20):
    r=crossing_info(o_tg,e); o1=o_tg[e,r['t']]
    rows.append((e, o1[8], y_eq(Wo,o1), y_eq(W_m2,o1), y_eq(W_m3,o1), r['ext'], r['margin']))
R=np.array(rows)
print('ep, actual y, y_eq orig, y_eq m=2, y_eq m=3, half-ext, margin(actual)')
print(R.round(4))
for c,nm in [(2,'orig'),(3,'m=2'),(4,'m=3')]:
    ok=~np.isnan(R[:,c]); mg=0.04-R[ok,5]-np.abs(R[ok,c])
    print('%s: predicted equilibrium margin: min %.4f, frac<0: %.2f, frac<0.002: %.2f'%(nm, mg.min(), (mg<0).mean(), (mg<0.002).mean()))
# --- 2. response ratio: y(t+3)-y(t) vs mean commanded y over t..t+2, descent steps
X=[];Y=[]
for e in range(100):
    r=crossing_info(o_tr,e)
    if r is None: continue
    for t in range(50,r['t']-3):
        J0=[jac(o_tr[e,t+k,10:17]) for k in range(3)]
        cy=np.mean([ (J0[k]@(0.05*a_tr[e,t+k,:7]))[1] for k in range(3)])*1000
        X.append(cy); Y.append((o_tr[e,t+3,1]-o_tr[e,t,1]) - (o_tr[e,t+3,46]-o_tr[e,t,46]))  # d(cube_y - eef_y) = d g2c y
X=np.array(X);Y=np.array(Y)*1000
print('d(g2c y) over 3 steps [mm] = r * mean cmd_y [mm/step]: slope (-r*3?)', np.polyfit(X,Y,1), 'corr %.3f'%np.corrcoef(X,Y)[0,1])
```