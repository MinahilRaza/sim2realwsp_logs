HYPOTHESIS: The target gripper is ~2.5-3x slower and lags each command reversal. The policy has no "wait for the fingers" behaviour: its lift is triggered on an arm-momentum schedule, so in the target the hand leaves before the fingers close. Anticipating with an earlier close alone gains too little time.

Run 34 shows the window from "fingers around the carton" (offset z < 0.07, laterally aligned) to lift start is ~8-13 steps in both environments. Target fingers need ~13 steps from fully open, or ~5-8 from a typical pre-shape. In seed 9 the policy already closed continuously through the whole 8-step window and still reached only 0.063. So "close as soon as the fingers are around the carton" would help some episodes (e.g. seed 0, +6 steps) but not reliably. Grasp height is not a constraint: training grasps at offsets 0.035-0.06 succeed 94-96% of the time.

A robust fix needs the lift switch itself to wait for finger closure. Run 28 showed the switch reorganises the whole of layer 1, so it should be intercepted where it originates. That is the first-layer units that read joint velocity and acceleration and flip at lift onset. I'll find the layer-0 units with the largest activation change between onset-6 and onset+3 in training. For each I'll record its pre-activation change, saturation, how much of its input weight comes from joint_vel/joint_acc versus position and gripper fields, and its current gap sensitivity. A handful of units dominating the switch would let a gap-dependent bias on those units delay it in a targeted way.

```python
_,P0all,H0all,_,_,_ = policy_forward(W, tr['obs'].reshape(-1,64)); P0all=P0all.reshape(100,500,256); H0all=H0all.reshape(100,500,256)
P0pre=np.array([P0all[k,t] for k,t in pre_idx]); P0post=np.array([P0all[k,t] for k,t in post_idx])
H0pre=np.array([H0all[k,t] for k,t in pre_idx]); H0post=np.array([H0all[k,t] for k,t in post_idx])
dH0=(H0post-H0pre).mean(0); dP0=(P0post-P0pre).mean(0)
# consistency of sign across episodes
cons=np.mean(np.sign(H0post-H0pre)==np.sign(dH0)[None,:],0)
order=np.argsort(-np.abs(dH0))[:15]
W0n = W['W0']  # acts on normalized inputs
fieldgroups={'jvel':range(35,42),'jacc':range(42,49),'jpos':list(range(14,35)),'m2e':range(0,7),'milk':range(7,14),'eef':range(49,60),'grip':range(60,64)}
# input contribution variance per field group for each unit (on training data)
Xn = normalize(tr['obs'].reshape(-1,64))
print('unit dH0 dP0 consistency | share of pre0 variance by field group (jvel jacc jpos m2e milk eef grip)')
for j in order:
    shares=[]
    for gname,idx in fieldgroups.items():
        idx=list(idx); shares.append(np.var(Xn[:,idx]@W0n[j,idx]))
    shares=np.array(shares)/np.sum(shares)
    print(f'{j:3d} {dH0[j]:+.2f} {dP0[j]:+.2f} {cons[j]:.2f} |', np.round(shares,2))
print('sum |dH0| top15 / total', (np.abs(dH0[order]).sum()/np.abs(dH0).sum()).round(2), ' n units |dH0|>0.5:', (np.abs(dH0)>0.5).sum())
```