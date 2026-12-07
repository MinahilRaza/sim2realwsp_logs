HYPOTHESIS: the target gripper is too weak to displace the compliant arm/door geometry when the door-side finger opens near the door, so finger 1 jams and the grasp wedges; pull slips are the same weakness under load—but the exact blocking geometry (door face vs shaft) is still unresolved

My door-normal estimate from the door-body→handle vector was wrong (that vector is diagonal), so the standoff numbers above are not meaningful. I will derive the door normal from the handle's motion during the early pull (the handle velocity at small hinge angles is along the door normal) and the door width axis from the handle's motion during the first part of the turn, then express the eef–handle offset and the finger-1 opening in that door frame for the wedge episodes and their training twins. The wedge should appear as finger 1 opening toward the door until the pad reaches a fixed clearance from the door face; in training the hand should move away from the door while opening.

```python
def door_axes(o):
    hinge=o[:,6]; m=(hinge>0.03)&(hinge<0.2); idx=np.where(m)[0]
    v=o[idx[-1],3:6]-o[idx[0],3:6]; n=v/np.linalg.norm(v)      # door normal (direction of handle motion when door opens)
    hq=o[:,13]; m2=(hq>0.05)&(hq<0.6)&(hinge<0.003); idx2=np.where(m2)[0]
    w=o[idx2[-1],3:6]-o[idx2[0],3:6]; w-= (w@n)*n; w[2]=0; w/=np.linalg.norm(w)  # in-plane horizontal axis (approx lever/width direction)
    return n,w
n,w=door_axes(tr['obs'][5]); print('door normal n=',np.round(n,3),' width axis w=',np.round(w,3))
# consistent across episodes? compare normal from training episodes 0..19 (should vary with door yaw +-14deg)
for e in [0,1,5,14]:
    n_e,w_e=door_axes(tr['obs'][e]); print(e,'n',np.round(n_e,3),'w',np.round(w_e,3))
def opening_in_door_frame(o,n,w,label):
    q0=o[:,60]; t15=np.argmax((q0>0.015)&(np.arange(500)>25))
    print(label)
    for t in range(t15-6,t15+24,3):
        off=o[t,10:13]; R=quat_to_R(o[t,52:56]); fy=R[:,1]
        print(f'  t={t:3d} q0={q0[t]:.4f} q1={o[t,61]:+.4f} handle-eef along n: {off@n:+.4f} along w: {off@w:+.4f} vertical: {off[2]:+.4f} | finger axis·n={fy@n:+.2f} handle={o[t,13]:+.3f}')
n5,w5=door_axes(tr['obs'][5])
opening_in_door_frame(tr['obs'][5],n5,w5,'TRAIN ep5'); opening_in_door_frame(tg['obs'][5],n5,w5,'TARGET ep5')
```