HYPOTHESIS: The target environment corrupts the cube-position observation (cube_pos, and therefore gripper_to_cube_pos) with a constant bias b ≈ (+0.0098, ~0, ~0) m and independent white Gaussian noise (σ ≈ 3.0 mm per axis); the dynamics are unchanged. The bias mis-aims the grasp by ~1 cm in x, which produces edge grasps and drops, and the noise adds action jitter.

Run 10 characterised the noise:
- Standard deviation is 3.0 / 2.9 / 2.9 mm per axis with excess kurtosis ≈ 0 (Gaussian).
- Lag-1 autocorrelation ≈ 0.02 (white) and cross-axis correlation ≈ 0.02 (independent).
- The y and z residual means are ≈ 0, so the bias is essentially x-only.

policy_forward reproduces the recorded actions to 3e-8, so I can treat the policy applied to clean training observations as the "intended" behaviour. The normaliser std for g2c_y is only 8.4 mm, so 3 mm of noise is a 0.35σ input perturbation on that channel, a sensitive pathway. Next I'll save notes and build the offline testbed. I'll corrupt the 100 clean training rollouts with the measured bias and noise (fixed seed) and measure how far the original policy's actions move from the clean actions in each task phase: approach, grasp/close, hold. That tells me how much harm comes from the bias and how much from the noise, and gives the yardstick for any fix. I expect the bias to cause a systematic arm-action shift during the approach and grasp, and the noise mostly zero-mean jitter.

```python
notes = """# Notes (cube-lift policy repair)
## Findings
- Target env: dynamics identical (dq/da=0.0025/joint, R2 .999 both envs). Initial states identical except cube_pos/g2c obs.
- Reward (true state) matches obs g2c exactly in train (median err 1e-8) but not in target (err 0.010) -> observation corruption only.
- Fitted from rewards (2643 approach steps): obs_cube = true + b + n, b=(+0.0098,-0.0009,-0.0002) stable over time; n white Gaussian, std 3.0/2.9/2.9 mm, lag1 ~0.02, indep axes. Same corruption in g2c (=cube_obs-eef exactly).
- Target success 16/20 vs 19/20 matched train. Failures: ep0,10 edge grasps (finger qpos ~0.0098 vs 0.021; true g2c_x -0.027) -> drops; ep11,18 drops w/ a7 dipping <0 ; ep8 fails in both.
- Held true g2c_x median: train -0.0074, target -0.0119 (grasp shifted toward +x of cube by bias).
- Approach-phase action jitter 3-5x larger in target (noise).
- Hold-phase period-2 action alternation is NORMAL (exists in train, lag1 -0.85..-0.91).
- normaliser std g2c_y = 8.4 mm (3mm noise = 0.35 sigma), clip_obs 10.
"""
open('/work/notes.md','w').write(notes)

rng = np.random.default_rng(0)
B_EST = np.array([0.0098, 0.0, 0.0]); SIG = 0.003
O = tr['obs'].copy(); E,T,_ = O.shape
noise = rng.normal(0, SIG, size=(E,T,3))
def corrupt(O, b=B_EST, n=noise):
    Oc = O.copy(); Oc[:,:,cp] += b + n; Oc[:,:,g2c] += b + n; return Oc
O_bn = corrupt(O); O_b = corrupt(O, n=0*noise); O_n = corrupt(O, b=0*B_EST)
A_clean = tr['actions']
# phases per train episode
iss_tr = tr['is_success'].astype(bool)
dist_tr = np.linalg.norm(O[:,:,g2c],axis=2)
phase = np.zeros((E,T),int)  # 0 approach, 1 grasp(reach..lift), 2 lifted, 3 other(not lifted after first lift)
for e in range(E):
    reach = np.argmax(dist_tr[e]<0.02) if (dist_tr[e]<0.02).any() else T
    fl = np.argmax(iss_tr[e]) if iss_tr[e].any() else T
    phase[e,:reach]=0; phase[e,reach:fl]=1; phase[e,fl:]=3; phase[e][iss_tr[e]]=2
def act(W,Oarr): return policy_act(W, Oarr.reshape(-1,60)).reshape(Oarr.shape[0],Oarr.shape[1],8)
def report(A, label):
    d = A - A_clean
    out=[]
    for ph,nm in enumerate(['approach','grasp','lifted','postdrop']):
        m=phase==ph
        out.append(f"{nm}: mean|da|arm={np.abs(d[m][:,:7]).mean():.3f} meanda_arm={np.round(d[m][:,:7].mean(0),3)} |da7|={np.abs(d[m][:,7]).mean():.3f} sign-flip a7={(np.sign(A[m][:,7])!=np.sign(A_clean[m][:,7])).mean():.3f}")
    print(label); print('  '+'\n  '.join(out))
A_bn = act(W_orig,O_bn); A_b=act(W_orig,O_b); A_n=act(W_orig,O_n)
report(A_b,'orig policy, bias only'); report(A_n,'orig policy, noise only'); report(A_bn,'orig policy, bias+noise')
print('phase counts', np.bincount(phase.ravel()))
```