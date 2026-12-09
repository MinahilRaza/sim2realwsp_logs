HYPOTHESIS: Near the goal the policy's closed loop (action → arm motion → q, qd, tip_vel, err observations → action) is unstable at ~5 Hz in both environments. In training, the reference generator's 8 rad/s² acceleration limit caps the resulting limit cycle at about ±0.008 rad, which is harmless. On the robot, `arm_ref_predict(0.2)` sent at 10 Hz lets the commanded joint swing ~10× more, so the same loop instability becomes a large oscillation that violates the 0.2 m/s hold-speed limit.

The sensitivity table shows the policy reads its inputs in nearly the same way in both environments (similar Jacobians), so the difference lies in the plant, not in the policy's operating point. The training wr1 dither has a period of exactly ~10 steps (5 Hz), and its reference amplitude of ±0.01 rad matches the acceleration-limit cap 8/ω² ≈ 0.008 rad. Next I will measure the plant's gain and phase from commanded target θ_des to measured q at the oscillation frequency, per joint, in both environments, using the DFT at the dominant bin of the hold phase. If the target gain is several times the training gain at ~4.5–5 Hz, the amplitude-limiter explanation holds, and the fix must lower the policy's own high-frequency loop gain.

```python
half = np.array([2.88, 1.833, 1.571, 2.793, 1.833, 2.880]); center=np.array([0.262, -1.309, 1.571, 0., 0., 0.])
def plant_ratio(theta, q, T):
    th=theta-theta.mean(0); qq=q-q.mean(0)
    n=len(th); f=np.fft.rfftfreq(n,T); A=np.fft.rfft(th,axis=0); B=np.fft.rfft(qq,axis=0)
    band=(f>3.5)&(f<6.0)
    out=[]
    for j in range(6):
        i=np.where(band)[0][np.argmax(np.abs(A[band,j]))]
        g=B[i,j]/A[i,j]; out.append((f[i], np.abs(g), np.angle(g,deg=True), np.abs(A[i,j])*2/n, np.abs(B[i,j])*2/n))
    return out
print('TARGET: theta_des(row k) -> arm_q(row k+1)')
for k in [1,2,5,6,9,10,13,17]:
    dfk=logs[k]; d=dfk['dist_tip_goal'].values; n0=int(np.argmax(d<0.05))+10
    th=dfk[[f'policy_arm_des[{i}]' for i in range(6)]].values[n0:-2]; q=dfk[[f'arm_q[{i}]' for i in range(6)]].values[n0+1:-1]
    r=plant_ratio(th,q,0.0218)
    print(k, ' '.join([f"{names6[j]}:f{r[j][0]:.2f} g{r[j][1]:.3f} ph{r[j][2]:+5.0f}" for j in range(6)]))
print('TRAIN: theta_des(step k) -> arm_q(end of step k)')
for e in [1,2,3,4,6,8]:
    L=400; d,v=dist_speed(tr,e); n0=int(np.argmax(d<0.05))+10
    a=np.clip(tr['actions'][e,n0:L,:6],-1,1); th=center+a*half; q=tr['arm_q'][e,n0:L]
    r=plant_ratio(th,q,0.02)
    print(e, ' '.join([f"{names6[j]}:f{r[j][0]:.2f} g{r[j][1]:.3f} ph{r[j][2]:+5.0f}" for j in range(6)]))
```