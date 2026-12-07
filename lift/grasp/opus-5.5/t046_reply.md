HYPOTHESIS: The target cube is about 3x heavier, which brings the grip close to its friction limit (grip force is already saturated). Held cubes therefore creep and are sometimes dropped, especially under jerky, chattering arm commands, and a too-weak lift effort adds to this. Early high grasps such as ep6 are chaotic one-offs rather than a systematic cause.

Grasp timing and height are essentially identical between matched pairs, and lift-off happens at the same step (about t = 100) in 16 of 20 target episodes. The heavy cube therefore does not generally prevent the lift, and ep6's high grasp is a chaotic divergence; training also has many high grasps (ep1 at -0.017) that lift fine. The exceptions are ep6 (never lifted), ep15 (lift-off at 102 in training, never in target), ep16 (never) and ep18 (lift-off at 422 against 197). Yet ep0 and ep8 lifted on time and still lost about 100 reward, so the cube must have been dropped or lowered after lift-off. Next I will list, for every target episode and its training twin, the lifted intervals and drop events, plus the cube-in-gripper offset and arm-command chatter just before each drop. If drops happen while held and coincide with chatter or slow creep, slip under the heavier load is the main mechanism. In that case the fix should reduce the inertial load and add payload support, not alter the grasp decision.

```python
def intervals(m):
    out=[];s=None
    for t,v in enumerate(m):
        if v and s is None: s=t
        if not v and s is not None: out.append((s,t)); s=None
    if s is not None: out.append((s,500))
    return out
for i in [0,8,15,16,18,6,3,10]:
    for nm,O,A in [('tr',Otr,Atr),('tg',Otg,Atg)]:
        cz=O[i,:,2]; ez=O[i,:,47]; w=O[i,:,56]-O[i,:,57]
        iv=intervals(cz>0.84)
        s=f"ep{i:2d} {nm} lifted {iv} "
        for (a_,b_) in iv:
            if b_<500:
                seg=slice(max(a_,b_-30),b_)
                ch=np.abs(np.diff(A[i,seg,:7],axis=0)).mean()
                s+=f"| drop@{b_}: off(cz-ez) {cz[b_-25]-ez[b_-25]:+.4f}->{cz[b_-1]-ez[b_-1]:+.4f} w {w[b_-1]:.4f} chatter {ch:.3f} a7 {A[i,seg,7].mean():+.2f}"
        print(s)
ch_all_tr = np.mean([np.abs(np.diff(Atr[i,150:400,:7],axis=0)).mean() for i in range(100) if (Otr[i,150:400,2]>0.84).all()])
ch_all_tg = np.mean([np.abs(np.diff(Atg[i,150:400,:7],axis=0)).mean() for i in range(20) if (Otg[i,150:400,2]>0.84).all()])
print("typical held chatter train %.3f target %.3f" % (ch_all_tr, ch_all_tg))
```