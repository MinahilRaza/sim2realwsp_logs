HYPOTHESIS: The main cause is the target controller's ±0.15 velocity cap together with the real Spot's slower response. The other target differences I found act only physically and are invisible to the network: the body stands about 8 cm lower (0.52 m vs ≈0.60 m), the body is level, sh1 reaches a different angle, and the box is slightly tilted. Fix A+B is the network-level correction for the cap.

The step-0 check shows no horizontal observation bias: the forearm point in the base frame is (0.660, 0.000) in the target vs (0.659, -0.003) in training. Vertically, however, the forearm sits 10 cm lower relative to the box centre (0.197 vs 0.299). Since the arm is in the identical push pose, this means the real robot stands about 8 cm lower than the simulated one; its base height is 0.52 m, the body-height command is zeroed, and the sim stood at ≈0.60 m. That explains why the forearm pushes lower and closer to the box surface. But the network is insensitive to ee_to_box z (|Δa| ≤ 0.004), so no input edit can or should fix it. One risk of Fix A remains to check: halving makes small velocity commands smaller (e.g. 0.06 → 0.03 m/s). If Spot's walking controller has a deadband, those would be lost. I will measure the measured-to-commanded velocity gain in the target logs, binned by command magnitude down to very small commands (lag-aligned with the fitted delays). If the gain stays close to 1 for small commands, A carries no deadband risk. If small commands are suppressed, I need a different scale or an offset.

```python
dl={'vx':(0,7),'vy':(1,19),'wz':(2,8)}
for nm,(i,d) in dl.items():
    xs=[];ys=[]
    for c in C:
        u=c[f'cmd_vel[{i}]'].values; y=(c[f'lin_vel_b[{i}]'] if i<2 else c['ang_vel_b[2]']).values
        # require command roughly constant over the previous 15 steps (steady state)
        L=len(u); idx=np.arange(d+15,L)
        stab=np.array([np.ptp(u[j-d-15:j-d+1]) for j in idx])<0.01
        xs.append(u[idx-d][stab]); ys.append(y[idx][stab])
    x=np.concatenate(xs); y=np.concatenate(ys)
    bins=[0.005,0.02,0.04,0.06,0.09,0.12,0.149,0.151]
    out=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(np.abs(x)>=lo)&(np.abs(x)<hi)
        if m.sum()>30: out.append('|cmd| %.3f-%.3f: n=%5d gain %.2f'%(lo,hi,m.sum(), np.median(y[m]*np.sign(x[m]))/np.median(np.abs(x[m]))))
    print(nm); print('\n'.join(out))
```