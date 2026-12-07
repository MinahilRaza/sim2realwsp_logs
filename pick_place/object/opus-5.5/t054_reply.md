HYPOTHESIS: The carton is about 3.6 cm shorter. The policy starts its gripper-closing sequence at the same approach state as in training, with the grip site at eef_z about 0.94–0.96 while still descending at about 4.7 mm/step; in training that is level with the 16 cm carton's top (rz about 0.078). With roughly 1 mm/step finger travel, the fingers reach carton width about 3.6 cm too high for the shorter carton.

Two data facts are now established. First, the gripper behaves as a near sign-integrator, moving about ±1 mm per step per finger regardless of command magnitude. Second, close onset (fingers below 0.035) occurs at the same absolute height in both environments: training median eef_z 0.959 (rz 0.078), target 0.92–0.98 (rz 0.05–0.12). The previous counterfactuals tested frames after onset, where finger-velocity feedback dominates. What matters is whether the onset itself, the first sign flips with fingers fully open, depends on perceived hand height. I will compute gripper pre-activation in the 15 steps before onset in both environments, with and without perceived-height remaps of +3.6 and +7 cm. If the pre-onset grip pre-activation rises as the hand descends and the remap lowers it by an amount comparable to its rise over about 10 steps, fix A would delay onset by the right amount. If not, I need a different pathway.

```python
def pre_onset_frames(D, on, lags=range(15,0,-1)):
    O=D['obs']; F=[];L=[]
    for i in range(O.shape[0]):
        t=on[i,0]
        if np.isnan(t) or t<20: continue
        t=int(t)
        for l in lags: F.append(O[i,t-l]); L.append(l)
    return np.array(F),np.array(L)
for name,D,on in [('TRAIN',tr,on_tr),('TARGET',tg,on_tg)]:
    F,L=pre_onset_frames(D,on)
    res={}
    for dzh in [0,0.036,0.07]:
        pg=pre_grip(remap_h(F,dzh)) if dzh else pre_grip(F)
        res[dzh]=[pg[L==l].mean() for l in range(15,0,-1)]
    print(name,'mean grip pre-activation by lag before onset (15..1):')
    for k,v in res.items(): print(f'  dzh {k:+.3f}',np.round(v,2))
    # eef_z rate before onset
    print('  mean eef_z by lag', np.round([F[L==l,51].mean() for l in range(15,0,-1)],3))
```