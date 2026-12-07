HYPOTHESIS: The target handle has a return spring that the training handle lacks, so the lever does not stay lodged between the open fingers as it does in training. With the lever no longer holding them open, the fingers close under the policy's mixed gripper commands. The policy reads the narrow finger width as "not engaged" and its turning drive collapses (width alone explains most of the gap), so the turn stalls and the handle springs back.

Finger width is the dominant factor. Putting the training width into target turning states raises turning strength from 0.40 to 0.92, while training asymmetry alone does nothing (0.36). Correcting the eef offset adds a smaller part (0.74 alone, 1.13 with width). So the policy treats "fingers wide open" as its cue to push, which holds in training only because the lever physically blocks the fingers from closing.

Two repair routes follow:
1. **Output side:** make the policy keep its fingers open during contact, as the lever did in training.
2. **Input side:** change how it reads finger width, so that a moderately closed gripper does not cancel the turn.

To judge the output route I need the gripper dynamics in the target turning phase, where fingers move freely (symmetric). I will measure how finger width changes per step under positive, negative, and sustained commands. I will also compare the policy's gripper command statistics per phase across both environments.

```python
def phase_labels(o):
    h=o[:,:,hq][...,0]; g=o[:,:,hg][...,0]; d=np.linalg.norm(o[:,:,S('handle_to_eef_pos')],axis=-1)
    lab=np.full(h.shape,'other',dtype=object)
    lab[(d>0.06)&(h<0.05)&(g<0.05)]='approach'; lab[(d<=0.06)&(h<0.05)&(g<0.05)]='engage'
    lab[(h>=0.05)&(g<0.05)]='turn'; lab[(g>=0.05)&(g<0.3)]='pull'; lab[g>=0.3]='open'
    return lab
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    lab=phase_labels(o)
    print(name, {p:(int((lab==p).sum()), round(float(a[...,7][lab==p].mean()),2), round(float((a[...,7][lab==p]>0).mean()),2), round(float(width(o)[lab==p].mean()),3)) for p in ['approach','engage','turn','pull','open']})
# target turning with free symmetric fingers: width dynamics
w=width(otg); s=(phase_labels(otg)[:,:-1]=='turn')&(np.abs(asym(otg)[:,:-1])<0.0005)&(w[:,:-1]>0.01)&(w[:,:-1]<0.07)
dw=np.diff(w,axis=1)[s]; c=atg[:,:-1,7][s]
for lo,hi in [(-1,-0.5),(-0.5,-0.1),(-0.1,0.1),(0.1,0.5),(0.5,1)]:
    ss=(c>=lo)&(c<hi); print(f' target free-finger turn cmd[{lo},{hi}) n={ss.sum()} dw/step {dw[ss].mean():+.5f}')
# run-length: sustained negative
cs=np.sign(atg[:,:,7]); runneg = (cs[:,:-3]<0)&(cs[:,1:-2]<0)&(cs[:,2:-1]<0)
s3 = s[:,:-2]&runneg; print(' after 3 neg cmds dw/step', np.diff(w,axis=1)[:,2:][s3].mean().round(5) if s3.sum() else None, s3.sum())
```