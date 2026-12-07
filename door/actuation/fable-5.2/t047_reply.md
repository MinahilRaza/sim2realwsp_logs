HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn is force-limited while joint 1 advances at near free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The run failed for a bookkeeping reason: in run 42 I reused the name `base` for an array of actions, which overwrote the robot-base position that the kinematics helper adds to the forward kinematics. The Jacobian only uses differences, so the base position cancels, but I will restore it properly instead of relying on that. I will re-estimate it as the mean of recorded gripper position minus the forward-kinematics position over recorded states, and check the residual against the 0.04 mm I recorded earlier. Then I will re-run the per-joint decomposition exactly as planned. The predictions are unchanged: joints 2 and 3 back-driven and loaded beyond capacity means they are the bottleneck; a large positive tangent coefficient with a small load on joint 1 means it is the driver.

```python
# restore the robot base position (overwritten by mistake in run 42)
rs = np.random.RandomState(0)
Oflat = tr['obs'].reshape(-1, 64)
ii = rs.choice(len(Oflat), 2000, replace=False)
rel = np.array([(lambda T: T[:3, 3] + T[:3, :3] @ tool)(fk_flange(Oflat[k_, 14:21])) for k_ in ii])
base = (Oflat[ii, 49:52] - rel).mean(0)
resid = Oflat[ii, 49:52] - rel - base
print("robot base position:", np.round(base, 4), " FK residual rms (mm):", round(float(np.sqrt((resid ** 2).sum(1).mean()) * 1000), 3))

def show_dec(e, lo, hi, D=tg, PL=PL_TG, delay=2):
    c_rec, c_new_o, loads, cmd_rec, cmd_o, rr, that = decompose(D, e, Wd=W_orig, PL=PL, delay=delay, lo=lo, hi=hi)
    _, c_new_e, _, _, cmd_e, _, _ = decompose(D, e, Wd=W_edit, PL=PL, delay=delay, lo=lo, hi=hi)
    return dict(r=rr, load=loads, cmd_rec=cmd_rec, cmd_edit=cmd_e, c_rec=c_rec, c_orig_model=c_new_o, c_edit_model=c_new_e)

for (lo, hi) in [(0.3, 0.85), (0.85, 1.1)]:
    print(f"\n######## window handle in ({lo}, {hi})  -- failing target episodes (mean over the 7)")
    acc = {}
    for e in fail_specific:
        d_ = show_dec(e, lo, hi)
        for k_, v_ in d_.items(): acc.setdefault(k_, []).append(v_)
    for k_ in ['r', 'load', 'cmd_rec', 'cmd_edit', 'c_rec', 'c_orig_model', 'c_edit_model']:
        m_ = np.mean(acc[k_], 0)
        extra = f"   sum {m_.sum():+.4f}" if k_.startswith('c_') else ""
        print(f"  {k_:13s}", np.round(m_, 3), extra)
print("  (r = tangent metres per rad of joint motion; load, cmd in action units; c_* = joint contribution to tangent speed, m/s)")

print("\n######## matched TRAINING episodes (no delay, training plant), window (0.85, 1.1)")
acc = {}
for e in fail_specific:
    c_rec, c_new, loads, cmd_rec, cmd_new, rr, that = decompose(tr, e, Wd=None, PL=PL_TR, delay=0, lo=0.85, hi=1.1)
    for k_, v_ in dict(r=rr, load=loads, cmd_rec=cmd_rec, c_rec=c_rec).items(): acc.setdefault(k_, []).append(v_)
for k_ in ['r', 'load', 'cmd_rec', 'c_rec']:
    m_ = np.mean(acc[k_], 0)
    extra = f"   sum {m_.sum():+.4f}" if k_.startswith('c_') else ""
    print(f"  {k_:13s}", np.round(m_, 3), extra)
print("PL_TG:", PL_TG, " PL_TR:", PL_TR)
```