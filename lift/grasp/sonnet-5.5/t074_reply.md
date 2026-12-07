HYPOTHESIS: the combination of a "close later" gate (fingers open and gz < −1.5 cm → keep a7 negative) and a "reopen" gate (cube more than 3 cm below the gripper → a7 negative) is safe and targets the failure pipeline.

The last result supports this: with the fingers forced open, the arm commands after the original close-onset have the same magnitude (1.27 vs 1.35) and a similar direction (cos 0.68, the same as the recorded post-close actions at 0.65) as the commands before it. So the arm keeps descending and the gate does not create a deadlock. In the worst case the descent rate before the close was 0.19 cm/step, so waiting costs 2–6 steps.

Now I'll build the edit as a function that returns the new weights, without saving. It repurposes the least influential units (layer 0: 153, 152, 167; layer 1: 168, 24), compensates their removed contribution by shifting the biases of downstream units, and encodes the thresholds in the units' input weights. First I'll write the notes so progress is stored, then check offline that the gate flips only the intended a7 signs.

```python
open('/work/notes.md','a').write("""
## Update after run 73
- Gripper command is SIGN-driven + integrated (closing speed -5.7mm/step independent of |a7|; verified run 66). Hold squeeze is saturated (c=1)
  in 11/17 drop events a7>0 for the 12 steps before the drop => drops are physical slips, NOT command dips (run 70).
- Divergence target vs train enters through joint_vel/joint_acc (swap test run 65: 0.122 of 0.140 |da7|); cube_quat/g2c contribute <0.02.
- Closing height at close onset (gz=cube_z-eef_z): clean-grasp rate 50% (gz<-3), 67% (-3..-2), 80% (-2..-1.5), >=94% (>=-1.5). Drop rate 30% for gz<=-2 vs ~6% for gz>-1.5.
  Tilt at lift >6deg: drop rate 35-40%.
- Absorbing 'closed-on-nothing' state: fingers closed (fs~1mm), cube 3.7-5.1cm below eef, a7 stuck +0.5..1, arm frozen. 5 of 9 train failures, target ep15.
  cube_quat x,y are -8..+6 sigma there (sd only 0.09) => OOD; opening fingers wakes the arm (|a| 0.01 -> 0.9).
- Plan (fallback-type gated edit, data-motivated): gate A: fs>72mm & gz<-1.5cm -> a7=-1 (delay close). gate B: gz<-3cm -> a7=-1 (reopen when cube far below).
  Units repurposed: L0 153,152,167; L1 168,24 (least influential), removal compensated through biases.
- Rejected: raising a7 in hold (useless: sign-driven & already saturated); scaling gz column (a7 gz-sensitivity only 0.037/cm).
- Optional alternative: attenuate W0[:,3:5] (cube_quat x,y) x0.5 - not target-specific, not adopted so far.
""")
mu = NORM['obs_mean']; s_ = np.sqrt(NORM['obs_var']+NORM['epsilon'])
print('mu/sd gz', mu[9], s_[9], ' f+', mu[56], s_[56], ' f-', mu[57], s_[57])
def build_gate_edit(thA=-0.015, thB=-0.030, fs_open=0.072, wz=0.004, wf=0.003, kappa=4.0, L0=(153,152,167), L1=(168,24), cA=4.0, cB=3.0):
    Wn = {k: np.array(load_original(k), dtype=np.float64).copy() for k in NAMES}
    X = normalize(TR_O.reshape(-1,60)); h0 = np.tanh(X@Wn['W0'].T+Wn['b0']); h1 = np.tanh(h0@Wn['W1'].T+Wn['b1'])
    m0 = h0.mean(0); m1 = h1.mean(0)
    jA, jF, jB = L0; mA, mB = L1
    for j in L0:                                   # compensate removal of layer-0 units
        Wn['b1'] += Wn['W1'][:,j]*m0[j]; Wn['W1'][:,j] = 0.0; Wn['W0'][j,:] = 0.0; Wn['b0'][j] = 0.0
    for m in L1:                                   # compensate removal of layer-1 units
        Wn['b2'] += Wn['W2'][:,m]*m1[m]; Wn['W2'][:,m] = 0.0; Wn['W1'][m,:] = 0.0; Wn['b1'][m] = 0.0
    # layer-0 gate features
    Wn['W0'][jA,9] = -s_[9]/wz;  Wn['b0'][jA] = (thA-mu[9])/wz            # +1 when gz < thA
    Wn['W0'][jB,9] = -s_[9]/wz;  Wn['b0'][jB] = (thB-mu[9])/wz            # +1 when gz < thB
    Wn['W0'][jF,56] = s_[56]/wf; Wn['W0'][jF,57] = -s_[57]/wf; Wn['b0'][jF] = (mu[56]-mu[57]-fs_open)/wf   # +1 when finger sum > fs_open
    # layer-1 gates
    Wn['W1'][mA,jA] = cA; Wn['W1'][mA,jF] = cA; Wn['b1'][mA] = -1.5*cA     # AND
    Wn['W1'][mB,jB] = cB; Wn['b1'][mB] = 0.0
    for m in L1:                                    # output: 0 when off, -kappa when on
        Wn['W2'][7,m] = -kappa/2; Wn['b2'][7] += -kappa/2
    return {k: v.astype(np.float32) for k,v in Wn.items()}
Wn = build_gate_edit()
def run_net(Wd, obs):
    x = normalize(obs.reshape(-1,60)); h0=np.tanh(x@Wd['W0'].T+Wd['b0']); h1=np.tanh(h0@Wd['W1'].T+Wd['b1']); return np.clip(h1@Wd['W2'].T+Wd['b2'],-1,1)
a_new = run_net(Wn, TR_O); a_old = run_net({k: np.array(load_original(k)) for k in NAMES}, TR_O)
da = np.abs(a_new-a_old); print('train all steps: mean|d arm| %.4f  mean|d a7| %.4f ; frac steps a7 sign flipped %.4f'%(da[:,:7].mean(), da[:,7].mean(), np.mean(np.sign(a_new[:,7])!=np.sign(a_old[:,7]))))
a_new_g = run_net(Wn, TG_O); a_old_g = run_net({k: np.array(load_original(k)) for k in NAMES}, TG_O)
print('target all steps: mean|d arm| %.4f ; sign flips %.4f'%(np.abs(a_new_g-a_old_g)[:,:7].mean(), np.mean(np.sign(a_new_g[:,7])!=np.sign(a_old_g[:,7]))))
print('recon check old net vs recorded (train):', np.abs(a_old-TR_A.reshape(-1,8)).max())
```