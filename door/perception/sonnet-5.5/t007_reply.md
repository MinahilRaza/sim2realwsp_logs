HYPOTHESIS: In the target, handle_pos (and the derived handle_to_eef_pos) is a corrupted sensor reading: the true value plus a constant world-frame bias of about +1 cm in x (0.0098 ± 0.0002) and independent white noise of about 2.8 mm std per axis. Everything else is clean. The policy then chases a biased, jittering handle target.

The characterization supports this. The noise is white (lag-1 autocorrelation about 0), independent across axes, and the per-episode mean offsets are all consistent with one constant. Only handle_pos and the derived handle_to_eef_pos are affected, and door_pos, door_to_eef, joints, gripper and eef are clean. A physical displacement cannot create jitter on a static object. Before editing I'll run three checks:

- **Bias or displacement:** If the bias is a sensor bias in the world frame, the target-minus-train handle offset should stay near (0.0098, 0, 0) as the door opens. If it were a physical displacement in the door frame, it would rotate with the hinge angle, giving about 4 mm of y offset at 0.4 rad.
- **Dynamics:** I'll check that the arm dynamics (joint-position response to actions) match between the two environments.
- **Sensitivity:** I'll measure how much 2.8 mm of noise and a 1 cm bias on the handle inputs move the policy's actions.

```python
# (1) dynamics check: dq(t) = q(t+1)-q(t) vs action, per env (arm joints), simple per-joint regression slope
q_idx = OBS_FIELDS['joint_pos']
def dyn_slope(O, A):
    q = O[..., q_idx]; dq = q[:,1:]-q[:,:-1]; a = A[:,:-1,:7]
    sl_ = [np.sum(dq[...,j]*a[...,j])/np.sum(a[...,j]**2) for j in range(7)]
    return np.array(sl_)
print('dyn slope train', dyn_slope(tr['obs'], tr['actions']).round(4))
print('dyn slope target', dyn_slope(O_tg, A_tg).round(4))
print('dyn slope train[:20]', dyn_slope(O_tr, A_tr).round(4))

# (2) sensor vs physical: diff of (handle-door) target-train as function of hinge angle, per-episode binned, paired
hing_tr, hing_tg = f(O_tr,'hinge_qpos')[...,0], f(O_tg,'hinge_qpos')[...,0]
v_tr = hp_tr - f(O_tr,'door_pos'); v_tg = hp_tg - f(O_tg,'door_pos')
bins = [(0.0,0.02),(0.05,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.45)]
for lo,hi in bins:
    rows=[]
    for e in range(20):
        mt = (hing_tr[e]>=lo)&(hing_tr[e]<hi)&(np.abs(f(O_tr,'handle_qpos')[e,:,0]-1.571)<0.05) if lo>=0.05 else (hing_tr[e]>=lo)&(hing_tr[e]<hi)&(np.arange(500)<10)
        mg = (hing_tg[e]>=lo)&(hing_tg[e]<hi)&(np.abs(f(O_tg,'handle_qpos')[e,:,0]-1.571)<0.05) if lo>=0.05 else (hing_tg[e]>=lo)&(hing_tg[e]<hi)&(np.arange(500)<10)
        if mt.sum()>=3 and mg.sum()>=3:
            rows.append((v_tg[e,mg].mean(0)-v_tr[e,mt].mean(0), mg.sum()))
    if rows:
        D = np.array([r[0] for r in rows]); 
        print(f'hinge [{lo},{hi}) n_eps={len(rows)} diff mean {D.mean(0).round(4)} SE {(D.std(0)/np.sqrt(len(D))).round(4)}')

# (3) sensitivity of policy actions to handle obs corruption
rng = np.random.default_rng(0)
idx_hp, idx_h2e = np.arange(3,6), np.arange(10,13)
Osub = O_tr[:, ::5].reshape(-1,64)
def act(o): return policy_act(current_weights(), o)
a0 = act(Osub)
for label, bias, sig in [('bias x +1cm',[0.01,0,0],0.0),('noise 2.8mm',[0,0,0],0.0028),('both',[0.0098,0,0],0.0028)]:
    o2 = Osub.copy(); n = rng.normal(0,sig,(len(o2),3)) + np.array(bias)
    o2[:,idx_hp]+=n; o2[:,idx_h2e]+=n
    da = act(o2)-a0
    print(label,'action change rms per dim', np.sqrt((da**2).mean(0)).round(3), ' | mean', da.mean(0).round(3))
print('rms action magnitude', np.sqrt((a0**2).mean(0)).round(3))
```