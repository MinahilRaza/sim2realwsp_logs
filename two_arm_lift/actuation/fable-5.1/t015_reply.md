HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

Freeing 14 low-influence units costs a mean action change of ≈0.03–0.05 (10% of entries change by >0.1), comparable to or smaller than the collateral change of the input-column rescale and much smaller than PPO's exploration noise, so an explicit per-joint damping pathway is affordable. Before building it, I check whether the learned damping is concentrated in a few layer-1 units (which would allow a more surgical "amplify the learned pathway" edit on robot0's W2 rows only) by decomposing each joint's velocity slope into per-unit contributions; and I check whether the learned damping slope persists at high velocities (conditioning on |v_j|>0.2 rad/s), because that determines how much extra damping is really needed in the overshoot regime.

```python
def h1_from_x(Wc, X):
    h0 = np.tanh(X@Wc['W0'].T + Wc['b0']); return np.tanh(h0@Wc['W1'].T + Wc['b1'])
# per-unit contribution to the diagonal damping slope
for j in [0,1,3,5]:
    xp = Xs.copy(); xp[:,40+j]+=1; xm = Xs.copy(); xm[:,40+j]-=1
    dh1 = (h1_from_x(W,xp)-h1_from_x(W,xm))/2   # [N,256]
    contrib = W['W2'][j]*dh1.mean(0)
    order = np.argsort(contrib)
    tot = contrib.sum(); neg = contrib[contrib<0].sum(); pos = contrib[contrib>0].sum()
    print(f"joint {j}: total slope {tot:.3f} (neg {neg:.3f}, pos {pos:.3f}); top-10 negative units {order[:10]} contrib {contrib[order[:10]].round(3)}; share of top10 in neg: {contrib[order[:10]].sum()/neg:.2f}")
# slope conditional on velocity magnitude
V = tr['obs'].reshape(-1,119)[idx,40:47]
for j in range(7):
    out=[]
    for lo,hi in [(0,0.05),(0.05,0.15),(0.15,0.3),(0.3,2)]:
        sel = (np.abs(V[:,j])>=lo)&(np.abs(V[:,j])<hi)
        if sel.sum()<30: out.append((lo,hi,None)); continue
        xp = Xs[sel].copy(); xp[:,40+j]+=1; xm = Xs[sel].copy(); xm[:,40+j]-=1
        sl = ((preclip_from_x(W,xp)-preclip_from_x(W,xm))/2)[:,j].mean()/np.sqrt(NORM['obs_var'][40+j])
        out.append((lo,hi,round(float(sl),2), int(sel.sum())))
    print(f"joint {j} slope by |v| bin:", out)
```