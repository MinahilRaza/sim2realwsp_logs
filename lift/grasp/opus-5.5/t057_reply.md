HYPOTHESIS: The target cube is about 3x heavier. With grip force saturated, the friction margin of the grasp is about 3x smaller, so diagonal grasps slip out, possibly triggered by dynamic loads from the policy's own step-to-step chattering commands (which feed back through the joint-acceleration inputs). Failed grasps then end in stalls and deadlocks.

The input-group swap on stalled states finds no single culprit. Several groups each restore part of the upward command: finger positions (+7 to +10 mm/step), gripper-to-cube vector (+7 to +10), cube pose (+3 to +6). In ep6 the joint-acceleration inputs alone account for +21 mm/step, because the stall there is a self-sustained ±20 mm/step chatter. So the stalls are entangled states with no clean, generalisable single-pathway fix. One remaining physical question is whether the slip-outs are triggered by dynamic loads the 20 Hz positions hide. I will compare the observed instantaneous joint accelerations (and the chatter of arm commands) in the 6 steps before each held-cube fall with those during stable holds, in both environments. If falls follow unusually high joint accelerations, damping the policy's acceleration-feedback pathway would be a cause-level way to protect the smaller friction margin. If not, I will settle on the lift-force and payload component plus a closed-empty recovery.

```python
def held_acc_stats(O,A,E):
    pre=[];base=[]
    for i in E:
        X=O[i]; acc=np.linalg.norm(X[:,38:45][:,[1,3,5]],axis=1); cz=X[:,2]
        held=cz>0.845
        fall=np.where((cz[:-1]>0.835)&(np.diff(cz)<-0.004))[0]
        excl=np.zeros(500,bool)
        for tf in fall:
            pre.append(acc[max(tf-6,0):tf].max()); excl[max(tf-20,0):tf+5]=True
        base.append(acc[held&~excl])
    base=np.concatenate(base)
    return np.array(pre), base
for nm,O,A,E in [('train',Otr,Atr,range(100)),('target',Otg,Atg,range(20))]:
    pre,base=held_acc_stats(O,A,E)
    # compare: max over random 6-step windows of stable holds
    rng_=np.random.default_rng(0); 
    win=[base[j:j+6].max() for j in rng_.integers(0,len(base)-6,2000)]
    print(f"{nm}: pre-fall max|acc_pitch| {np.round(pre,2)}  | stable 6-step-window max: median {np.median(win):.2f} q90 {np.percentile(win,90):.2f} q99 {np.percentile(win,99):.2f}")
```