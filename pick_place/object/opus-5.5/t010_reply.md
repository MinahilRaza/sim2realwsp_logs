HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy's descent and close trigger are keyed to absolute hand height and arm configuration rather than to the carton's observed height, so it closes too high (on the gable top or on air).

The remembered Panda DH parameters reproduce eef_pos to 0.4 mm max error (rms 0.09 mm), with the base at (-0.50, -0.10, 0.912) and a 0.0965 m tool offset, and eef_quat equal to the flange frame rotated -45° about z. Both were checked against the data, so I can trust Cartesian readouts of actions. Next I'll build a commanded Cartesian displacement from each action, FK(q + 0.05a) − FK(q), and check it against the recorded next-step hand motion. I'll also fit a simple joint-tracking response from data (actual Δq vs 0.05a), a kinematic model of the data rather than physics, so later I can probe where the policy would stop descending. The readout is validated if commanded vz correlates strongly with the actual Δz.

```python
def fk_eef(q):
    T=fk_flange(q); return T[:3,3]+sol[:3]+T[:3,2]*sol[3]
def fk_batch(Q): return np.array([fk_eef(q) for q in Q])
def cmd_disp(obs, act):
    q=obs[...,14:21]; return fk_batch(q+0.05*np.clip(act[...,:7],-1,1)) - fk_batch(q)
# validation on train ep 0 and target ep 0
for d,e in [(tr,0),(tg,0)]:
    o=d['obs'][e]; a=d['actions'][e]
    cd=cmd_disp(o[:-1],a[:-1]); act=o[1:,49:52]-o[:-1,49:52]
    print('corr per axis', [np.corrcoef(cd[:,k],act[:,k])[0,1].round(3) for k in range(3)],
          'ratio', [np.round(np.polyfit(cd[:,k],act[:,k],1)[0],3) for k in range(3)])
# joint tracking: dq_t vs 0.05 a_t and dq_{t-1}
o=tr['obs'][:20]; a=tr['actions'][:20]
dq=o[:,1:,14:21]-o[:,:-1,14:21]
for j in range(7):
    y=dq[:,1:,j].ravel(); X=np.c_[0.05*np.clip(a[:,1:-1,j],-1,1).ravel(), dq[:,:-1,j].ravel()]
    c,_,_,_=np.linalg.lstsq(X,y,rcond=None); r=y-X@c
    print(j, np.round(c,3), 'R2 %.3f'%(1-r.var()/y.var()))
```