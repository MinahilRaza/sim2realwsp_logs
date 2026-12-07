HYPOTHESIS: the target's contact dynamics differ (cube/finger/table properties). The result is not a small shift: matched successful episodes have the same return but their trajectories differ, with cube position differences of 1–2 cm and a7 differences up to 2. So the target mostly adds contact-triggered perturbations of the arm state (joint_acc, joint_vel, finger positions), to which this jittery policy responds with early or erratic gripper commands.

Now I'll compare the statistics of the policy's inputs (joint_vel, joint_acc, gripper_qvel and the finger-sum) between train and target in each phase, using all train episodes and the target episodes, to see which channel carries a systematic target-specific shift, and I'll measure how sensitive a7 is to those channels.

```python
def phase_stats(O, A, lo, hi, tag):
    o = O[:, lo:hi].reshape(-1,60)
    n = (o-NORM['obs_mean'])/np.sqrt(NORM['obs_var']+NORM['epsilon']) if isinstance(NORM,dict) and 'obs_mean' in NORM else None
    return o, n
print(type(NORM), list(NORM.keys()) if isinstance(NORM,dict) else None)
for lo,hi in [(0,80),(80,150),(150,500)]:
    ot = tr['obs'][:, lo:hi].reshape(-1,60); og = tg['obs'][:, lo:hi].reshape(-1,60)
    for nm in ['joint_vel','joint_acc','gripper_qvel']:
        sl = OBS_FIELDS[nm]
        print(lo,hi,nm,'rms tr', np.sqrt((ot[:,sl]**2).mean()).round(3), 'tg', np.sqrt((og[:,sl]**2).mean()).round(3),
              ' 99pct|x| tr', np.percentile(np.abs(ot[:,sl]),99).round(2), 'tg', np.percentile(np.abs(og[:,sl]),99).round(2))
# a7 sensitivity to input groups: zero out group in normalized space on train obs and compare a7 / arm actions
Wc = current_weights()
Otr_all = tr['obs'].reshape(-1,60)
x_all = normalize(Otr_all)
def act_from_x(x):
    h0=np.tanh(x@Wc['W0'].T+Wc['b0']); h1=np.tanh(h0@Wc['W1'].T+Wc['b1']); return np.clip(h1@Wc['W2'].T+Wc['b2'],-1,1)
base = act_from_x(x_all)
print('recon err', np.abs(base-tr['actions'].reshape(-1,8)).max())
for nm in ['joint_vel','joint_acc','gripper_qvel','gripper_qpos','joint_pos','joint_pos_cos','joint_pos_sin','eef_pos','eef_quat','eef_quat_site','cube_quat','cube_pos','gripper_to_cube_pos']:
    sl = OBS_FIELDS[nm]
    x2 = x_all.copy(); x2[:,sl] = 0  # normalized 0 = mean
    a2 = act_from_x(x2)
    dd = np.abs(a2-base)
    print(f"{nm:20s} mean|d a7| {dd[:,7].mean():.3f}  mean|d arm| {dd[:,:7].mean():.3f}")
```