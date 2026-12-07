HYPOTHESIS: the policy's close decision is calibrated to the training arm's descent speed (commit at ~5.5–8 cm above the carton centre because the hand will be at 5.5 cm by the time the fingers close); in the target the hand descends ~30% slower and 2 steps late, so the fingers close while the hand is still 7–12 cm up and 2–3 cm off-centre, toppling or mis-gripping the carton.

The committed-close states confirm the mismatch: training commits at median d_z 0.056 m, d_xy 0.010 m; target at d_z 0.07–0.12 m, d_xy 0.017 m, and in the four non-grasping target episodes (2, 10, 15, 16) the commit comes at d_z 0.09–0.12 m and even earlier in time than in training despite the slower arm. a7 is the output most sensitive to joint_vel and joint_acc (1.75, 1.65 vs 0.91 for the relative position), so the velocity/acceleration reading is a plausible channel for the mis-timing. I will now map the policy's gripper pre-activation as a function of height above the carton and vertical hand speed in both environments, and run counterfactuals on target approach states (velocity columns ×1.39, acceleration columns ×2, bias shift of a7) to see which change moves the close decision back to training-like heights. Confirmation: in training the pre-activation crosses zero near d_z≈0.06 with the hand still descending; in the target it crosses at larger d_z, and the velocity/acc rescale shifts it back.

```python
def feats(o):
    dz=o[...,ep_pos][...,2]-o[...,mp][...,2]; dxy=np.linalg.norm(o[...,ep_pos][...,:2]-o[...,mp][...,:2],axis=-1)
    vz=np.gradient(o[...,ep_pos][...,2],axis=-1)*20
    return dz,dxy,vz
def pre7(o,W_):
    x=normalize(o); h0=np.tanh(x@W_['W0'].T+W_['b0']); h1=np.tanh(h0@W_['W1'].T+W_['b1']); return (h1@W_['W2'].T+W_['b2'])[...,7]
def approach_mask(o,pf):
    m=np.zeros(o.shape[:2],bool)
    for e in range(o.shape[0]):
        t1=pf[e,1] if pf[e,1]>0 else 250; m[e,30:t1]=True
    return m
for name,o,pf in [('train',tr['obs'],tr['phase_first_step']),('target',tg['obs'],tg['phase_first_step'])]:
    dz,dxy,vz=feats(o); p7=pre7(o,W); m=approach_mask(o,pf)&(dxy<0.03)
    print(name,': bins of d_z (approach, dxy<0.03): mean pre7, P(a7>0), mean vz, n')
    for lo,hi in [(0.03,0.05),(0.05,0.06),(0.06,0.07),(0.07,0.08),(0.08,0.10),(0.10,0.12),(0.12,0.15),(0.15,0.2)]:
        s=m&(dz>=lo)&(dz<hi)
        if s.sum()>0: print(f'  [{lo:.2f},{hi:.2f}) pre7 {p7[s].mean():+5.2f}  P(close) {np.mean(p7[s]>0):.2f}  vz {vz[s].mean():+6.3f}  n {s.sum()}')
# eef vertical speed statistics during approach when 0.06<dz<0.12
for name,o,pf in [('train',tr['obs'],tr['phase_first_step']),('target',tg['obs'],tg['phase_first_step'])]:
    dz,dxy,vz=feats(o); m=approach_mask(o,pf)&(dz>0.06)&(dz<0.12)&(dxy<0.03)
    print(name,'descent speed vz in [0.06,0.12] band: mean',np.round(vz[m].mean(),3),'median',np.round(np.median(vz[m]),3))
```