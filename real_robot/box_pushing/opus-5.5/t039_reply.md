HYPOTHESIS: The main cause of target failure is the controller's ±0.15 per-component base velocity cap, half the trained range. It distorts the direction of the policy's walking commands and halves its speed. Together with the real robot's slower lateral response, this produces warped approach and orbit paths and box overshoot. Fix A (uniform half-scaling of the velocity outputs with last_action compensation) turns the target into a time-scaled copy of training.

The ceiling under perfect time-scaling is the fraction of training rollouts that succeed within 30 s: 49% over all 100 (38% for the 16 matched starts), versus the observed 3/16 = 19% in the target. So a path-faithful fix has real headroom, but no fix can recover the full 72%, because the base cannot exceed 0.15. I will now compare candidate output mappings quantitatively on all recorded policy outputs (training and target). The candidates are the original under the cap, Fix A with s = 0.5 (exact), softer uniform scalings s = 0.6 and 0.75, and a per-axis alternative Z that halves only vx, the usually unsaturated axis. For each I will report the direction error relative to the training-intended command, the speed ratio and the orbit-radius distortion. I expect s = 0.5 to give zero distortion at the cost of slightly lower median speed. Intermediate s or Z would trade a little distortion for speed; if their distortion stays small while speed rises a lot, they are worth considering.

```python
def exec_map(a, srow):
    ap = a[:,:3]*np.array(srow)
    return np.clip(0.3*np.clip(ap,-1,1),-0.15,0.15)
cands = {'orig(cap)':[1,1,1], 'A s=0.5':[0.5,0.5,0.5], 's=0.6':[0.6,0.6,0.6], 's=0.75':[0.75,0.75,0.75], 'Z vx*0.5':[0.5,1,1]}
for lab,A_ in [('train outputs',Atr),('target outputs',Atg)]:
    intended = 0.3*np.clip(A_[:,:3],-1,1)
    u=intended/0.3; mu=np.linalg.norm(u,axis=1)>0.1
    print(lab)
    for nm,sr in cands.items():
        ex=exec_map(A_,sr); v=ex/0.3
        cos=(u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)+1e-9); ang=np.rad2deg(np.arccos(np.clip(cos,-1,1)))[mu]
        sp=(np.linalg.norm(v,axis=1)/np.linalg.norm(u,axis=1))[mu]
        m2=(np.abs(intended[:,1])>0.05)&(np.abs(intended[:,2])>0.05)
        rr=(np.abs(ex[m2,1])/np.abs(ex[m2,2]))/(np.abs(intended[m2,1])/np.abs(intended[m2,2]))
        print('  %-10s dir err mean %5.2f p90 %5.2f | speed ratio mean %.3f | orbit radius distortion |log| mean %.3f, frac>10%% %.2f'%(nm, ang.mean(), np.percentile(ang,90), sp.mean(), np.abs(np.log(rr)).mean(), (np.abs(rr-1)>0.1).mean()))
```