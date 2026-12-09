HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's slower, laggier command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The saved edit C (velocity read-outs ×0.5, gripper velocity ×0, error read-out ×1.35) addresses both.

The last block failed before computing anything: the name `lat` (the step-test table) had been overwritten by an array in an earlier block. I will reload the step test under a new name and rerun the same independent check. As before, the robot plant is built from the robot code (filter, τ = 0.1 s reference, `predict(0.2)` passing ≈86.5% of the goal, zero-order hold at the 0.109 s send interval) plus the measured SDK step response, and the training plant from its code. With these I will compare loop gain margins for the original and C. The prediction is: original robot loop ≥1 near 4–5 Hz, training below 1, and C below 1 on the robot.

```python
latdf = pd.read_csv('/data/robot_checks/arm_latency.csv')
g2=latdf[latdf.duration==0.2]
tt=np.arange(0,0.6,0.002); resp=[]
for r_,gg in g2.groupby('repeat'):
    resp.append(np.interp(tt, np.r_[0,gg.t_rel_s.values], np.r_[0,gg.step_fraction.values]))
step=np.clip(np.mean(resp,0),0,None)
imp=np.diff(np.r_[0,step])
def sdk_freq(f): return np.array([np.sum(imp*np.exp(-1j*2*np.pi*fi*tt)) for fi in np.atleast_1d(f)])
def plant_code_robot(f, T=0.0218, Ts=0.109):
    w=2*np.pi*f; z=np.exp(-1j*w*T)
    filt=0.5/(1-0.5*z); R=1/(1+1j*w*0.10); pred=0.135*R+0.865
    zoh=np.sinc(f*Ts)*np.exp(-1j*w*Ts/2)
    return filt*pred*zoh*sdk_freq(f)
def plant_code_train(f, T=0.02):
    w=2*np.pi*f; z=np.exp(-1j*w*T)
    return 0.5/(1-0.5*z)*np.exp(-1j*w*0.04)/(1+1j*w*0.10)*np.exp(-1j*w*0.006)
Gr=plant_code_robot(fq); Gt=plant_code_train(fq)
for f0 in [1,3,4,5,6]:
    i=np.argmin(np.abs(fq-f0)); print(f'{f0}Hz code-robot |G| {abs(Gr[i]):.3f} ph {np.degrees(np.angle(Gr[i])):+.0f} | code-train |G| {abs(Gt[i]):.3f} ph {np.degrees(np.angle(Gt[i])):+.0f} | ARX robot wr1 {abs(arx_freq(*G_tg[5],fq[i],0.0218)):.3f} el0 {abs(arx_freq(*G_tg[2],fq[i],0.0218)):.3f}')
def loop_code(Hs, G): return np.array([np.linalg.eigvals(G[fi]*(Hs[:,fi,:6,:].mean(0)*half[:,None])) for fi in range(len(fq))])
for name in ['orig','C']:
    Ho,Hc=Hs_cache[name]
    Jr=jac_W(W_orig if name=='orig' else Wc,S_tr[idx_tr]); Htr=H_from_J(S_tr[idx_tr],Jr,fq,0.02)
    Er_o=loop_code(Ho,Gr); Er_c=loop_code(Hc,Gr); Et=loop_code(Htr,Gt)
    print(f'{name}: code-based robot loop max|lam|@phase0 [low|mid|high] osc {cross_mag(Er_o,0.3,2):.2f}|{cross_mag(Er_o,2,4):.2f}|{cross_mag(Er_o,4,10):.2f} calm {cross_mag(Er_c,0.3,2):.2f}|{cross_mag(Er_c,2,4):.2f}|{cross_mag(Er_c,4,10):.2f} | code-based train loop {cross_mag(Et,0.3,2):.2f}|{cross_mag(Et,2,4):.2f}|{cross_mag(Et,4,10):.2f}')
```