HYPOTHESIS: the policy itself drives a 4.6 Hz limit cycle in the target environment — its commanded joint targets oscillate with std up to 0.38 rad (wr1) vs ~0.07 in training while the reference generator and arm merely follow — so some feedback signal it relies on (likely the joint/fingertip velocity used for damping, or the joint position lag) arrives later or differently on the real robot than in training

The breakdown shows the oscillation originates in the policy output (des std 0.38 → filtered 0.28 → reference 0.058 → measured q 0.067 for wr1): the arm tracks the reference faithfully, so the instability is in the policy's loop, not an actuator artefact. The likely destabilizer is a change in the timing of the signals the policy uses for damping. I now check the real robot's reported joint velocities against the finite difference of the measured positions (lag, gain, noise), and the same for training, and also the position-measurement lag between `arm_q` and the SDK command, for the real robot vs the sim. Confirmation: on the robot the reported `arm_qd` lags d(arm_q)/dt by several steps or is scaled differently, whereas in training it matches to within noise.

```python
def vel_check(q, qd, dt=0.02, maxlag=10, label=''):
    fd = np.gradient(q, dt)  # central difference
    # correlation and best lag between fd and qd
    best = (None,-2)
    for k in range(-maxlag, maxlag+1):
        if k>=0: c = np.corrcoef(fd[:len(fd)-k], qd[k:])[0,1]
        else: c = np.corrcoef(fd[-k:], qd[:len(qd)+k])[0,1]
        if c>best[1]: best=(k,c)
    # gain: regression slope of qd on fd at best lag
    k=best[0]
    if k>=0: a,b = fd[:len(fd)-k], qd[k:]
    else: a,b = fd[-k:], qd[:len(qd)+k]
    slope = np.dot(a-a.mean(), b-b.mean())/np.dot(a-a.mean(), a-a.mean())
    return best[0], best[1], slope, np.std(qd), np.std(fd)

print("TARGET: lag of reported arm_qd relative to finite-difference of arm_q (k>0 = qd lags), corr, gain")
for e in [1,2,5,9,13]:
    df = logs[e]; L = tg['length'][e]
    row=[]
    for j in range(6):
        q = df[f'arm_q[{j}]'].values[:L].astype(float); qd = df[f'arm_qd[{j}]'].values[:L].astype(float)
        k,c,s,sd1,sd2 = vel_check(q,qd)
        row.append(f"{J[j]}:k={k:+d} c={c:.2f} g={s:.2f}")
    print(e, ' '.join(row))
print("\nTRAINING: obs arm_qd (noisy) vs finite diff of obs arm_q_rel; and sim arm_qd vs sim arm_q")
for e in [1,2,3,10,20]:
    L = tr['length'][e]; row=[]
    for j in range(6):
        q = tr['obs'][e,:L, OBS_FIELDS['hist5_arm_q_rel']][:,j]; qd = tr['obs'][e,:L, OBS_FIELDS['hist5_arm_qd']][:,j]
        k,c,s,_,_ = vel_check(q,qd)
        row.append(f"{J[j]}:k={k:+d} c={c:.2f} g={s:.2f}")
    print(e, ' '.join(row))
# Also: is the target obs arm_q the same as measured arm_q (hist5_arm_q_rel + default)?
e=1; df=logs[e]; L=tg['length'][e]
default = np.array([0.0, -3.14, 3.06, 0.0, 0.0, 0.0, 0.0])
qobs = tg['obs'][e,:L, OBS_FIELDS['hist5_arm_q_rel']] + default
qmeas = df[[f'arm_q[{j}]' for j in range(7)]].values[:L].astype(float)
print("obs q vs measured q max diff:", np.abs(qobs-qmeas).max())
```