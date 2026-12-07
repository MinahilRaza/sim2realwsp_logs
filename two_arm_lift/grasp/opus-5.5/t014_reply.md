HYPOTHESIS: the policy's arm sequence is timed for an 8-step gripper close, and robot0's target gripper needs about 16. The arms lift or move away before robot0 has a secure grasp, and the half-closed robot0 gripper is sometimes read as a failed grasp and reopened.

The forward pass reproduces the recorded actions exactly (error about 3e-8) in both datasets, so counterfactual passes are reliable. Now the causal test. On training states around grasp0 onset (8 steps before to 10 after), I will make robot0's gripper look as if it were closing more slowly: gap larger by 0.01, 0.02 or 0.03 m, and/or a target-like closing velocity. I will measure the change in robot0's lift drive (A0_z·a), robot1's lift drive, and a[7]. I will also print the normalisation scale of the gripper fields, to see how strongly each input is weighted. If a larger robot0 gap reduces the lift drive, the policy already "waits" on robot0's gripper, and the failure must come from a closing gap that looks closed too early. If not, the lift is driven by other cues.

```python
sd = np.sqrt(NORM['obs_var']+NORM['epsilon']); mu = NORM['obs_mean']
for i in [65,66,67,68,115,116,117,118]: print(i, 'mean %.4f sd %.4f'%(mu[i],sd[i]))
lz0 = lambda a: a[...,0:7]@A0[2]; lz1 = lambda a: a[...,8:15]@A1[2]
def collect(d, nE, phase_idx, lo, hi):
    S=[]
    for e in range(nE):
        g=d['phase_first_step'][e,phase_idx]
        if g<0: continue
        for t in range(max(0,g+lo), min(499,g+hi)): S.append(d['obs'][e,t])
    return np.array(S)
S = collect(tr,100,2,-8,10)
base = np.asarray(policy_act(W,S))
print('n states', len(S), 'base lz0 %.6f lz1 %.6f a7 %.3f'%(lz0(base).mean(), lz1(base).mean(), base[:,7].mean()))
for dg in [0.01,0.02,0.03]:
    for vel in [None, 0.039]:
        S2=S.copy(); S2[:,65]+=dg/2; S2[:,66]-=dg/2
        if vel is not None: S2[:,67]=-vel; S2[:,68]=vel
        a2=np.asarray(policy_act(W,S2))
        print('dgap',dg,'vel',vel,' d lz0 %.6f  d lz1 %.6f  d a7 %.3f  d a15 %.3f'%((lz0(a2)-lz0(base)).mean(), (lz1(a2)-lz1(base)).mean(), (a2[:,7]-base[:,7]).mean(), (a2[:,15]-base[:,15]).mean()))
```