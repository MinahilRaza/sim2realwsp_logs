HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy detects contact through gripper_qvel: closing velocity makes it descend, stopped fingers make it lift. Because target closing velocity is only one-third of training's, the policy reads the slowly closing fingers as "almost stopped" and lifts before contact.

The contact-sensor test confirms the mechanism in training. One step after grasp onset, putting back a closing finger velocity (width speed -0.08 m/s) changes the intended dz from +0.6 to -15 mm/step on average (lift → descend). Putting back the earlier, wider finger width changes almost nothing. So the lift is triggered by the finger velocity dropping to zero, and the relevant fix is to recalibrate how the network reads finger velocity (fix A: scale the gripper_qvel W0 columns by the speed ratio). To set k from data rather than from one episode, I'll estimate the free-motion finger speed plateau in both environments: the opening at episode start and sustained no-contact strokes. I'll also check that the two fingers behave the same.

```python
# plateau of initial opening: max per-finger qvel in steps 1..25
def plateau(O):
    v=O[:,1:25,62]; v2=-O[:,1:25,63]
    return v.max(1), v2.max(1)
p_tr=plateau(O_tr); p_tg=plateau(O_tg)
print('train opening plateau f1 median %.4f [%.4f %.4f]  f2 %.4f'%(np.median(p_tr[0]),p_tr[0].min(),p_tr[0].max(),np.median(p_tr[1])))
print('target opening plateau f1 median %.4f [%.4f %.4f]  f2 %.4f'%(np.median(p_tg[0]),p_tg[0].min(),p_tg[0].max(),np.median(p_tg[1])))
# closing strokes: per-finger most negative qvel within 15 steps after close onset (no contact before)
def close_peak(O,onsets):
    return np.array([min(O[e,on:on+20,62].min(), (-O[e,on:on+20,63]).min()) for e,on in enumerate(onsets)])
print('train closing peak per-finger median %.4f'%np.median(close_peak(O_tr,otr_)), ' target %.4f'%np.median(close_peak(O_tg,otg_)))
# whole-data 99th pct of |qvel| when not in grasp
for nm,O,P in [('train',O_tr,tr['phases']),('target',O_tg,tg['phases'])]:
    v=np.abs(O[:,:,62]).ravel(); print(nm,'|qvel| p99 %.4f p99.9 %.4f'%(np.percentile(v,99),np.percentile(v,99.9)))
k_open=np.median(p_tr[0])/np.median(p_tg[0]); print('k from opening plateau', round(k_open,3))
```