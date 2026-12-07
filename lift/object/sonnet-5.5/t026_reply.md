HYPOTHESIS: the policy's position feedback in the hold phase has no integral action, so the extra weight of the larger, heavier target cube settles the hand about 5-6 mm lower. The fix should feed the extra weight forward as a joint-action bias that is active only while the cube is held. The network already has native "holding" units (layer 1: 125 and 191 positive, 64 and 104 negative) that can supply the gating.

The width and cube-z corrections barely change the hold units, so the weaker hold-mode activation in the target is a consequence of the sagged hand pose, not a reading problem. That also means the native gate (about 0.9 in the target hold) is slightly degraded in the target. Before building the edit, I need the gate's time profile over whole episodes (especially the first 20 steps, when the gripper starts nearly closed) and its value in each phase, for several candidate units and combinations.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def gate_profile(o, e, units_pos=(125,), units_neg=(64,)):
    h1 = policy_forward(W, o[e])[4]
    g = [ (1+h1[:,u])/2 for u in units_pos ] + [ (1-h1[:,u])/2 for u in units_neg ]
    return np.mean(g,axis=0), h1
cands = {'125':((125,),()), '125+64':((125,),(64,)), '125+191+64+104':((125,191),(64,104)), '125+191+13':((125,191,13),())}
ts = [0,1,2,3,5,8,12,20,40,70,85,88,90,95,100,120,200,400]
print('t           ', ts)
for nm,(up,un) in cands.items():
    for envn,o in [('tr',o_tr),('tg',o_tg)]:
        gs=np.array([gate_profile(o,e,up,un)[0] for e in range(20)])
        print('%-16s %s mean gate:'%(nm,envn), gs[:,ts].mean(0))
        if nm=='125+64' : print('    min over eps', gs[:,ts].min(0), '\n    max over eps', gs[:,ts].max(0))
# approach/descent: worst-case gate values over all train steps before closing (t in 15..tc-3)
for nm,(up,un) in cands.items():
    mx=[]; mn=[]
    for envn,o in [('tr',o_tr),('tg',o_tg)]:
        for e in range(len(o)):
            g=gate_profile(o,e,up,un)[0]; w=o[e,:,56]-o[e,:,57]; tc=40+np.argmax(w[40:]<0.07)
            if w[tc]>=0.07: continue
            mx.append(g[15:tc-2].max()); 
    print('%-16s max gate during approach/descent (t=15..tc-3) over eps: mean %.3f  95pct %.3f max %.3f'%(nm,np.mean(mx),np.percentile(mx,95),np.max(mx)))
```