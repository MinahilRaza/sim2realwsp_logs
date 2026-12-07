HYPOTHESIS: the target gripper closes about 9% less, so the pinch on the handle is not held when the pull starts. In 18 of 18 opened target episodes finger 1 is pushed to its open limit right as the turn completes (against 5 of 94 in training). The handle is then hooked by one finger rather than pinched, and the door can fall back. The policy dithers its a7 sign during the turn (about 55% positive in both environments), so the gripper integrator sits mid-range with little squeeze margin.

Next I need to understand how the policy computes a7, to find an input-driven way to make it close firmly during grasp and pull. I'll check how the a7 sign depends on the gripper state and phase in the training data: a7 against finger width, finger velocity, handle distance and the turn angle. I'll look at the correlations and a coarse breakdown by phase, to see whether the dithering is a feedback loop on finger width or velocity.

```python
# Phase by handle angle & distance; relation of a7 to gripper obs, in train (all 100) and target (20)
def phase_masks(O):
    d=np.linalg.norm(O[...,10:13],axis=-1); h=np.abs(O[...,hq])
    return d,h
d_tr,h_tr=phase_masks(O_tr); d_tg,h_tg=phase_masks(O_tg)
w_tr=O_tr[...,60]-O_tr[...,61]; w_tg=O_tg[...,60]-O_tg[...,61]
def stats(O,A,d,h,w,name):
    ph={'approach(d>0.05)':d>0.05,'near,h<0.3':(d<=0.05)&(h<0.3),'turning 0.3-1.4':(h>=0.3)&(h<1.4),'turned >1.4':(h>=1.4)}
    for k,m in ph.items():
        a=A[...,7][m]; ww=w[m]; gv=(O[...,62]-O[...,63])[m]
        print(f"{name:7s}{k:20s} n={m.sum():6d} a7 mean {a.mean():+.3f} frac>0 {np.mean(a>0):.2f} width {ww.mean():.4f} corr(a7,width) {np.corrcoef(a,ww)[0,1]:+.2f} corr(a7,gvel) {np.corrcoef(a,gv)[0,1]:+.2f}")
stats(O_tr,A_tr,d_tr,h_tr,w_tr,'train'); stats(O_tg,A_tg,d_tg,h_tg,w_tg,'target')
# a7 autocorrelation: sign-flip rate in turning phase
def flip_rate(A,m):
    s=np.sign(A[...,7]); f=(s[:,1:]!=s[:,:-1])&m[:,1:]&m[:,:-1]; return f.sum()/(m[:,1:]&m[:,:-1]).sum()
mt_tr=(h_tr>=0.3)&(h_tr<1.4); mt_tg=(h_tg>=0.3)&(h_tg<1.4)
print("sign flip rate turning: train", flip_rate(A_tr,mt_tr), "target", flip_rate(A_tg,mt_tg))
```