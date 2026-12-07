HYPOTHESIS: Lower gripper–handle friction in the target. The policy's turning motion relies on friction to keep the hand on the lever; in the target the hand drifts off (axially and radially by 2–4 cm), and the policy's own correction toward the handle is too weak to hold it there, so the handle stalls before the latch releases.

The action gap between matched states is spread over many hidden units (the top 10 units explain only 30–43%). So there is no single "turning" unit to fix, and a pathway-level edit (inputs or outputs) is more appropriate than unit surgery. One natural pathway is how the policy reads the hand-to-handle offset. If its learned position correction is weak, training friction hid that, and it can't fight the slip in the target. I'll measure the policy's effective task-space stiffness: shift handle_pos and handle_to_eef by ±1 cm along each lever-frame axis, compute the change in commanded force (J·0.05·Δa), and fit ΔF = K·δ. This uses training holding states and target states. A K that pulls the hand toward the handle but with small gain, especially axially, supports a "read the offset more strongly" edit; a K near zero or with the wrong sign means the policy doesn't servo on that input at all.

```python
def stiffness(O,e,t,eps=0.01):
    u,tt,n=lever_vecs(O,e); Jq=Jac(O[e,t,14:21])*0.05*1000; B=np.stack([u[t],tt[t],n[t]])  # rows lever axes in world
    base=O[e,t].copy(); K=np.zeros((3,3))
    for k in range(3):
        fs=[]
        for s in [+1,-1]:
            o=base.copy(); dv=s*eps*B[k]
            o[3:6]+=dv; o[10:13]+=dv   # handle displaced by dv relative to everything else
            a=act(o[None])[0]; fs.append(B@(Jq@a[:7]))
        K[:,k]=(fs[0]-fs[1])/(2*eps*100)   # force (mm/step) per cm of handle displacement
    return K
for name,O in [('tr',O_tr),('tg',O_tg)]:
    Ks=[]
    for e,t,r in pairs:
        tt_ = t if name=='tg' else r
        Ks.append(stiffness(O,e,tt_))
    Ks=np.array(Ks); print(name,'mean K (rows: force rad/tang/ax, cols: handle shift rad/tang/ax), mm/step per cm\n',Ks.mean(0).round(2),'\n sd\n',Ks.std(0).round(2))
```