HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E6, with the drive tapered by height, removes E4's hover trap. Aligned target grippers now descend in every height bin (-12, -2, -9, -17 mm/step, against about 0 to +5 for E4 at 2.5-3.5 cm). The main stall correction is kept: robot0 at -8.2/+20.4, outward about 2.5× downward, and robot1 at +1.8/+9.2. The cost is lower gating of robot0's higher stuck states (mean gate 0.43 vs 0.56). E6 stays exactly zero in training and keeps the +2.0/+2.2 cm hold raise.

I prefer E6: a hover trap would turn a correctly recovered arm into a sure failure, while partial coverage of higher stalls only forgoes some benefit.

Before saving it, I'll check that it does not interfere with the 10 recorded target successes. For each successful episode and arm, before its first grasp, I'll report the number of gate-on steps and the change in commanded vertical and outward motion. Interference would show up as gate-on time just before grasp onset, which is when the gripper is at about -1 to +1 cm and should be off.

```python
def first_grasp(D, e_i, r):
    w_ = np.where(D['phases'][e_i, :, 2+r])[0]; return int(w_[0]) if len(w_) else 500
rows_=[]
for e_i in range(20):
    if not tg['success'][e_i]: continue
    for r in (0,1):
        tg_ = first_grasp(tg, e_i, r)
        Ox = tg['obs'][e_i, :tg_]
        if len(Ox)==0: continue
        gv = gate_vals(WE6, Ox, m=(71,224))[r]
        on = np.where(gv>0.5)[0]
        last10 = gv[max(0,tg_-10):tg_].mean() if tg_>0 else np.nan
        dz=do=np.nan
        if len(on):
            Oo = Ox[on]; inward_v = -(Oo[:,13+3*r:15+3*r]); uin = inward_v/np.maximum(np.linalg.norm(inward_v,axis=-1,keepdims=True),1e-6)
            c0_ = cart_of(Oo, policy_act(orig,Oo), r); c1_ = cart_of(Oo, policy_act(WE6,Oo), r)
            dz = (c1_[:,2]-c0_[:,2]).mean()*1000; do = -((c1_[:,:2]-c0_[:,:2])*uin).sum(-1).mean()*1000
        rows_.append(dict(seed=int(tg['seed'][e_i]), arm=r, first_grasp=tg_, gate_on_steps=len(on), gate_last10=round(float(last10),2), dz_mm=round(float(dz),1), dout_mm=round(float(do),1)))
print(pd.DataFrame(rows_).to_string())
```