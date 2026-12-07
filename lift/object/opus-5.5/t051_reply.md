HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm). The bigger cube also holds the fingers wider than in training (gap/cube-width the same, but widths 49–70 mm vs 25–56 mm), and the network treats that as a reason to hold lower (median ~4.4 mm, up to 26 mm). ep2 fails separately from an approach collision.

Finger inputs in target carry are not clipped, but they sit between the training carry range and the open-finger range. Normalized x56 is about 0 vs −0.5 in training carry, and 1.8 when open. So the network partly reads a held large cube as "fingers still open". If it saw training-like widths, the arm would sit 4.35 mm higher but also 7.8 mm further back in x. The gripper command would drop by 0.09. That matters: in carry a7 is positive only 70–80% of the time, and the sign-based gripper relies on that majority to keep squeezing. The cause-level fix is to make the network read finger width relative to the larger cube, by recalibrating the gripper_qpos input through W0/b0. Two physically motivated variants:
- R_add: subtract the size difference, 3.5 mm per finger.
- R_mul: scale finger positions by 2.10/2.45 ≈ 0.857.

The open-finger approach reading changes too, so I will measure, on all recorded states in both environments:
- approach-phase action changes;
- the step when the gripper starts to close, relative to the original;
- the carry equilibrium rise (7-D model, using the edited network's own sensitivity);
- the carry gripper-command positive fraction.

I will compare these against E1/E2. A recalibration is acceptable only if approach and closing barely change and carry grip does not weaken.

```python
W0_o, b0_o = orig['W0'], orig['b0']
i56, i57 = 56, 57
def W_recal(kind, base=None):
    Wd = dict(base if base is not None else orig); W0n = W0_o.copy(); b0n = b0_o.copy()
    if kind == 'add':
        s = np.zeros(60); s[i56] = 0.0035; s[i57] = -0.0035
        b0n = b0_o - W0_o @ (s/sd)
    elif kind == 'mul':
        r = 2.10/2.45
        for i in (i56, i57):
            b0n = b0n + W0_o[:, i]*(r-1)*mn[i]/sd[i]; W0n[:, i] = W0_o[:, i]*r
    Wd['W0'] = W0n; Wd['b0'] = b0n; return Wd
def act(Wd, O): return np.asarray(policy_forward(Wd, O.reshape(-1,60))[5]).reshape(O.shape[:-1]+(8,))
A0 = {'train': act(orig, O_tr), 'target': act(orig, O_tg)}
def close_step(A_, h):   # first step (t>=20) the gripper command turns positive and stays mostly positive for 5 steps
    out_ = []
    for e in range(A_.shape[0]):
        pos = A_[e,:,7] > 0
        c_ = [t_ for t_ in range(20, 495) if pos[t_:t_+5].mean() >= 0.8]
        out_.append(c_[0] if c_ else -1)
    return np.array(out_)
CS0 = {'train': close_step(A0['train'], h1tr), 'target': close_step(A0['target'], h1tg)}
def evaluate(Wd, label):
    line = [label]
    for env, O, h in [('train', O_tr, h1tr), ('target', O_tg, h1tg)]:
        A1 = act(Wd, O); d_ = A1 - A0[env]
        ap_ = (h[:,:,125] < -0.9); ap_[:, :20] = False
        cr_ = (h[:,:,125] > 0.9) & (O[:,:,2] > 0.83)
        cs1 = close_step(A1, h); dcs = cs1 - CS0[env]
        rises = []
        for e in range(O.shape[0]):
            s_ = carry_sel(O, h, e)
            if len(s_) < 50: continue
            Oe = O[e, s_]; F = d_[e, s_, :7].mean(0)
            Me = np.zeros((7,7))
            for j_ in range(7):
                dqv = np.zeros(7); dqv[j_] = hq
                Me[:, j_] = (np.asarray(policy_forward(Wd, move_obs(Oe, dqv))[5])[:,:7].mean(0) - np.asarray(policy_forward(Wd, move_obs(Oe, -dqv))[5])[:,:7].mean(0))/(2*hq)
            rises.append(Jk[2] @ (-np.linalg.solve(Me, F)) * 1000)
        rises = np.array(rises)
        line.append(f'{env}: appr mean|da| {np.abs(d_[ap_][:, :7]).mean():.4f} p99 {np.percentile(np.abs(d_[ap_][:, :7]).max(1), 99):.3f} | close-step shift med {np.median(dcs):+.0f} |>3| {np.mean(np.abs(dcs)>3):.2f} | carry a7>0 {np.mean(A0[env][cr_][:,7]>0):.3f}->{np.mean(A1[cr_][:,7]>0):.3f} | rise mm med {np.median(rises):.1f} [{rises.min():.1f},{rises.max():.1f}]')
    print('\n   '.join(line))
for lab_, Wd in [('E1', Ws['E1']), ('E2', Ws['E2']), ('R_add', W_recal('add')), ('R_mul', W_recal('mul')), ('E1+R_add', W_recal('add', Ws['E1']))]:
    evaluate(Wd, lab_)
```