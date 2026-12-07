HYPOTHESIS: in the target, finger 0 opens too slowly and then jams against the handle during the approach, so the hand stalls about 3.5 cm from the handle instead of closing to about 2 cm, and the grasp and turn never happen.

Episodes 5 and 14 show it directly. In the target the hand stops at distance ≈ 0.035 and stays there, with q0 stuck near 0.019 (ep 5) while q1 is fully open (−0.039). The matched training episodes get to 0.016–0.02 with both fingers open around 0.035. So the stall is a physical blockage: finger 0 is still part-closed when the hand reaches the handle, the hand cannot advance over the handle, and the policy flaps its a7 between open and close. The policy's a7 depends strongly on gripper_qpos[1] and gripper_qvel[1] (sensitivities 0.27 and 0.23), which are the healthy finger's channels. Next I'll see in which direction the hand is blocked, using the components of handle_to_eef in the failing and matching episodes, and how long the gripper-open phase lasts compared with when the hand arrives.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def comps(e, ts):
    print('--- ep',e,'t | TARGET h2e(x,y,z) q0 | TRAIN h2e(x,y,z) q0')
    for t in ts:
        a=O_tg[e,t,F['handle_to_eef_pos']]; b=O_tr[e,t,F['handle_to_eef_pos']]
        print('%3d | %+.3f %+.3f %+.3f %.3f | %+.3f %+.3f %+.3f %.3f'%(t,*a,O_tg[e,t,60],*b,O_tr[e,t,60]))
for e in [5,14]: comps(e, list(range(30,100,5)))
# across all 20 matched eps: hand-to-handle components at t=45,55,65 for target vs train, and q0
for t in [45,55,65,80]:
    a=O_tg[:,t,F['handle_to_eef_pos']]; b=O_tr[:,t,F['handle_to_eef_pos']]
    print('t',t,'mean h2e target',a.mean(0),'train',b.mean(0),' q0 target %.4f train %.4f'%(O_tg[:,t,60].mean(),O_tr[:,t,60].mean()),
          ' dist target %.3f train %.3f'%(np.linalg.norm(a,axis=1).mean(),np.linalg.norm(b,axis=1).mean()))
# time when q0 first exceeds 0.03 (opening done) vs time when dist first < 0.03
def first(x,cond): 
    return np.array([np.argmax(cond(r)) if cond(r).any() else -1 for r in x])
q0o_tr=first(O_tr[:,:,60],lambda r:(r>0.03)&(np.arange(500)>30)); q0o_tg=first(O_tg[:,:,60],lambda r:(r>0.03)&(np.arange(500)>30))
d_tr=np.linalg.norm(O_tr[:,:,F['handle_to_eef_pos']],axis=2); d_tg=np.linalg.norm(O_tg[:,:,F['handle_to_eef_pos']],axis=2)
print('t(q0>0.03) train',q0o_tr); print('t(q0>0.03) target',q0o_tg)
print('t(dist<0.03) train',first(d_tr,lambda r:r<0.03)); print('t(dist<0.03) target',first(d_tg,lambda r:r<0.03))
print('t(sign a7 first <0 after 20) train', first(A_tr[:,:,7],lambda r:(r<0)&(np.arange(500)>20))); print('target', first(A_tg[:,:,7],lambda r:(r<0)&(np.arange(500)>20)))
```