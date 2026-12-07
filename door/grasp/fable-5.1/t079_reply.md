HYPOTHESIS: in marginal contacts the policy's gripper set-point stays at "fully open" because the state still looks like an approach (hand short of the handle, arm moving), so it never clamps the engaged lever; the target's lower friction makes such marginal contacts and in-grasp lever slides more frequent.

Unit 148 is a "near handle" unit that switches on at d≈0.04 while the fingers are still opening (0.018 → 0.031 over the next 9 steps), so an extra closing term through it would risk stopping the fingers short of the lever width; a simple output bias has the same risk. To judge that risk quantitatively I need the gripper's actuation model: I'll fit a data model of the fingers (an internal target moving ±δ per step with the sign of a7, clipped to the joint range, followed by a first-order lag) on the free-motion part of all training episodes (steps 0–45, before contact), then use it to predict how the finger opening at contact changes if some weakly negative commands flip sign. This is a model of the data, not of the policy.

```python
from scipy.optimize import minimize
def sim_fingers(a7, delta, lag, g0=0.0208, tgt0=0.0208, n=None):
    n=len(a7) if n is None else n
    g=np.zeros(n); tgt=tgt0; gg=g0
    for t in range(n):
        g[t]=gg
        tgt=np.clip(tgt-delta*np.sign(a7[t]),0.0,0.04)   # + = close = decreasing opening
        gg=gg+lag*(tgt-gg)
    return g
def loss(p):
    delta,lag=p; err=0
    for e in range(0,100,2):
        T=45; gs=sim_fingers(Atr[e,:T,7],delta,lag); err+=((gs-Otr[e,:T,60])**2).sum()
    return err
res=minimize(loss,[0.002,0.3],method='Nelder-Mead'); print(res.x, res.fun)
delta,lag=res.x
e=3; gs=sim_fingers(Atr[e,:60,7],delta,lag)
print("ep3 sim vs real f1, t=30..57:"); print(np.c_[np.arange(30,58),gs[30:58].round(4),Otr[e,30:58,60].round(4),Atr[e,30:58,7].round(2)][::3])
# predicted opening at t_contact under bias c on a7 (free motion assumption) 
for c in [0.0,0.15,0.3,0.5]:
    ops=[]
    for e in range(100):
        tc=int(np.argmax(d[e]<0.03)) if (d[e]<0.03).any() else 60
        gs=sim_fingers(Atr[e,:tc+1,7]+c,delta,lag); ops.append(gs[tc])
    ops=np.array(ops); print(f"bias {c}: predicted f1 at contact mean {ops.mean():.4f} p10 {np.percentile(ops,10):.4f} min {ops.min():.4f}")
print("actual f1 at contact mean", np.mean([Otr[e,int(np.argmax(d[e]<0.03)),60] for e in range(100) if (d[e]<0.03).any()]).round(4))
```