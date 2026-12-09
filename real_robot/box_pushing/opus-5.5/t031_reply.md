HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap (direction distortion, fixed exactly by Fix A) plus a longer base response lag (vy ≈ 0.5 s vs 0.14 s). The box tilt is probably partly physical (it varies between rollouts and co-varies with box height), so I will not "correct" it.

The box tilt at rest ranges from 1.3° to 6.8°, changes within episodes and correlates with box height (r up to 0.82). That points to a physically leaning or warped box, not a pure mocap offset. Since the policy may be reading it correctly and the effect is small (mean |Δa| ≈ 0.02), I am leaving box_rot unchanged. Next I want to decide whether Fix A should also rescale the policy's base-velocity inputs (base_lin_vel x,y and yaw rate × 2). In the half-speed world, the policy would then see velocities consistent with its commands, as in training. Doing so also doubles measurement noise. I will compare the high-frequency noise of measured base velocity in training and target, using the residual after a 0.3 s moving average. I will also measure how much the ×2 input rescaling changes Fix A's actions on target observations. If target noise × 2 stays within the training noise range and the action change is small but consistent, the input rescaling is a safe consistency addition. If it amplifies noise beyond training levels, I will leave it out.

```python
def hf_noise(sig, w=15):
    k=np.ones(w)/w; sm=np.convolve(sig,k,'same'); return np.std((sig-sm)[w:-w])
nt=[];nr=[]
for c in C:
    nt.append([hf_noise(c['lin_vel_b[0]'].values),hf_noise(c['lin_vel_b[1]'].values),hf_noise(c['ang_vel_b[2]'].values)])
for k in range(30):
    n=int(tr['length'][k]); o=tr['obs'][k,:n]
    nr.append([hf_noise(o[:,0]),hf_noise(o[:,1]),hf_noise(o[:,5])])
nt=np.array(nt).mean(0); nr=np.array(nr).mean(0)
print('HF noise std (vx,vy,wz): target', nt.round(4), ' target x2', (2*nt).round(4), ' train', nr.round(4))
# effect of x2 velocity-input rescaling on top of fix A
def make_fixAB(s=0.5, vin=2.0):
    W=make_fixA(s); W['W0'][:,[0,1,5]] *= vin; return W
WAB=make_fixAB()
for lab,X in [('target',Otg[::5]),('train',Otr[::5])]:
    Xe=X.copy(); Xe[:,34:37]*=0.5
    if lab=='train': Xe[:,[0,1,5]]*=0.5   # in a half-speed world the train-like situation would show half velocities
    aA=np.clip(fwd(WA,Xe),-1,1); aAB=np.clip(fwd(WAB,Xe),-1,1)
    print(lab,'|aAB-aA| mean', np.abs(aAB-aA).mean(0).round(3), ' p90', np.percentile(np.abs(aAB-aA),90,axis=0).round(3))
```