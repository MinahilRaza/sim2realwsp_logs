HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy descends feedforward to the absolute height it learned for the training pot (its descent depends on perceived joint configuration, not on the observed handle height), so its fingers land on the higher bar or rim.

Run 52 found a constant joint-space shift per arm that raises the grip site by 2.75-2.87 cm (sd ≤ 0.7 cm) across all training configurations, with under 1° of hand rotation. A perception shift built from it should therefore act like a uniform 2.8 cm raise of the arm's learned path.

Next I'll apply the perceived-observation transform in the approach model and compare target approach paths in the handle frame for:
- the original policy;
- the shifted perception;
- as reference, the model's training-environment paths of the original policy at the same seeds.

The transform lowers perceived q, cos and sin by the joint shift, lowers eef and handles by 2.8 cm and the pot by 1.4 cm, and leaves gripper_to_handle unchanged. Confirmation would be shifted target paths whose height above the bar, at the moment the gripper comes over the bar radially, matches the training reference rather than the original target value.

```python
def perceive(obs, dz, dz_pot=None):
    """Perceived observation: world (arms, handles) shifted down by dz; pot centre by dz/2 (scaled-pot geometry)."""
    o = obs.copy(); k = dz/0.028
    if dz_pot is None: dz_pot = dz/2
    for r in (0,1):
        b=50*r; d = DQ[r]*k
        q = o[...,19+b:26+b] - d
        o[...,19+b:26+b] = q; o[...,26+b:33+b] = np.cos(q); o[...,33+b:40+b] = np.sin(q)
        o[...,56+b] -= dz
    o[...,9] -= dz; o[...,12] -= dz; o[...,2] -= dz_pot
    return o
def model_rollout_T(W, D, ep, T, tf):
    # wrapper: same as model_rollout but policy sees tf(obs)
    global policy_act
    pa = policy_act
    def pa2(W_, obs_): return pa(W_, tf(obs_))
    policy_act = pa2
    try: out = model_rollout(W, D, ep, T=T)
    finally: policy_act = pa
    return out
def handle_frame_path(traj):
    R = quat_to_mat(traj[:,3:7])
    d0 = np.einsum('tji,tj->ti', R, traj[:,54:57]-traj[:,7:10]); d1 = np.einsum('tji,tj->ti', R, traj[:,104:107]-traj[:,10:13])
    d1[:,1] *= -1; d1[:,0] *= -1      # robot1: + = outward
    return d0, d1
def approach_summary(paths):
    # paths: list of (T,3) handle-frame arrays; report z when radial offset first > -0.02, and z/y at t=10,20,30
    zs=[]; z10=[]; y10=[]; z20=[]; y20=[]; zmin=[]
    for p in paths:
        i = np.argmax(p[:,1] > -0.02) if (p[:,1]>-0.02).any() else -1
        zs.append(p[i,2] if i>=0 else np.nan); z10.append(p[10,2]); y10.append(p[10,1]); z20.append(p[20,2]); y20.append(p[20,1]); zmin.append(p[:,2].min())
    return dict(z_when_over_bar=np.nanmean(zs), frac_over=np.mean(~np.isnan(zs)), z10=np.mean(z10), y10=np.mean(y10), z20=np.mean(z20), y20=np.mean(y20), zmin=np.mean(zmin))
W = current_weights(); T=36
res = {}
for nm,D,eps,tf in [('TRAIN orig',tr,range(20),lambda o:o),('TARGET orig',tg,range(20),lambda o:o),
                    ('TARGET perceive2.8',tg,range(20),lambda o: perceive(o,0.028))]:
    P0=[];P1=[]
    for ep in eps:
        trj,_ = model_rollout_T(W,D,ep,T,tf); d0,d1 = handle_frame_path(trj); P0.append(d0); P1.append(d1)
    for r,P in ((0,P0),(1,P1)):
        s = approach_summary(P); print(nm, 'robot',r, {k:round(float(v),3) for k,v in s.items()})
    res[nm]=(P0,P1)
```