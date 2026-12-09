HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's slower, laggier command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The saved edit C (velocity read-outs ×0.5, gripper velocity ×0, error read-out ×1.35) addresses both.

The far-phase changes of C are concentrated in the wrist roll wr1 (mean 0.33 rad), which moves the fingertip only through its 5 cm lever. The other joints change by 0.05–0.12 rad. Fewer commands come close to joint limits than in the original (18% vs 28% within 0.05 rad), so the approach posture is not pushed into limits. So far all margin numbers rest on ARX plant models fitted to the oscillating robot data. For independent confirmation I will build the robot plant from the robot code plus the step test, without the ARX:
- action filter;
- reference generator (small-signal first order, τ = 0.1 s);
- `predict(0.2)` ≈ r + 0.865·(g − r);
- zero-order hold at the 0.109 s send interval;
- SDK arm response taken from the measured 0.2 s step response.

The training plant from its code is filter → 0.04 s delay → τ = 0.1 s reference. I will then recompute the loop gain margins for the original and C. If this code-based model also puts the original robot loop at or above 1 near 4–5 Hz, the training loop below 1, and C below 1, the conclusion no longer depends on the ARX fit.

```python
# SDK step response (duration 0.2) -> impulse response on a fine grid
g2=lat[lat.duration==0.2]
tt=np.arange(0,0.6,0.002); resp=[]
for r_,gg in g2.groupby('repeat'):
    resp.append(np.interp(tt, np.r_[0,gg.t_rel_s.values], np.r_[0,gg.step_fraction.values]))
step=np.clip(np.mean(resp,0),0,None); step[-1]=step[-1]
imp=np.diff(np.r_[0,step])  # per 2 ms
def sdk_freq(f):
    return np.array([np.sum(imp*np.exp(-1j*2*np.pi*fi*tt)) for fi in np.atleast_1d(f)])
def plant_code_robot(f, T=0.0218, Ts=0.109):
    w=2*np.pi*f; z=np.exp(-1j*w*T)
    filt=0.5/(1-0.5*z)
    R=1/(1+1j*w*0.10)                      # reference r follows goal g (small signal)
    pred=0.135*R+0.865
    zoh=np.sinc(f*Ts)*np.exp(-1j*w*Ts/2)
    return filt*pred*zoh*sdk_freq(f)
def plant_code_train(f, T=0.02):
    w=2*np.pi*f; z=np.exp(-1j*w*T)
    return 0.5/(1-0.5*z)*np.exp(-1j*w*0.04)/(1+1j*w*0.10)*np.exp(-1j*w*0.006)
Gr=plant_code_robot(fq); Gt=plant_code_train(fq)
for f0 in [1,3,4,5,6]:
    i=np.argmin(np.abs(fq-f0)); print(f'{f0}Hz code-robot |G| {abs(Gr[i]):.3f} ph {np.degrees(np.angle(Gr[i])):+.0f} | code-train |G| {abs(Gt[i]):.3f} ph {np.degrees(np.angle(Gt[i])):+.0f} | ARX robot wr1 {abs(arx_freq(*G_tg[5],fq[i],0.0218)):.3f} el0 {abs(arx_freq(*G_tg[2],fq[i],0.0218)):.3f}')
def loop_code(Hs, G):
    return np.array([np.linalg.eigvals(G[fi]*(Hs[:,fi,:6,:].mean(0)*half[:,None])) for fi in range(len(fq))])
for name in ['orig','C']:
    Ho,Hc=Hs_cache[name]
    Jr=jac_W(W_orig if name=='orig' else Wc,S_tr[idx_tr]); Htr=H_from_J(S_tr[idx_tr],Jr,fq,0.02)
    Er_o=loop_code(Ho,Gr); Er_c=loop_code(Hc,Gr); Et=loop_code(Htr,Gt)
    print(f'{name}: code-based robot loop max|lam|@phase0 [low|mid|high] osc {cross_mag(Er_o,0.3,2):.2f}|{cross_mag(Er_o,2,4):.2f}|{cross_mag(Er_o,4,10):.2f} calm {cross_mag(Er_c,0.3,2):.2f}|{cross_mag(Er_c,2,4):.2f}|{cross_mag(Er_c,4,10):.2f} | code-based train loop {cross_mag(Et,0.3,2):.2f}|{cross_mag(Et,2,4):.2f}|{cross_mag(Et,4,10):.2f}')
```