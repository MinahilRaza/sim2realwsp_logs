HYPOTHESIS: the velocity shear is not usable, but the finger-0 pinned-at-arrival problem might be reducible by opening the gripper earlier (anticipation) through a few layer-1 units that carry the "keep closed while approaching" part of a7.

The velocity shear misfires: with A + V, a7 sign flips in the turn phases (t = 60–150) rise from 6% (A alone) to 22–26% in both environments, and mean |Δa| roughly triples, because during grasp and handle turning the fingers move together laterally (qvel0 ≈ +qvel1), which the shear treats as a lag. Only 3 of the 5 lag episodes showed the velocity signature anyway (ep 7, 16, 6; eps 5 and 14 did not). So I reject it and keep A alone for now. For the early-opening idea, the anticipation signal is a7 itself: it sits at +0.5 until the hand is about 9 cm from the handle, and the gripper stays closed until arrival (c ≈ +0.7), so the finger has to open under contact. A global a7 bias would also weaken the grasp and turn phases, so I want units that carry the closing drive specifically during the far approach. I'll decompose a7 into per-unit contributions W2[7,k]·h1_k and compare their means across phases: far approach (t 8–28), near approach (28–45), turn (60–150), hold (260–500). Units with a large positive contribution in the far approach and close to zero in the other phases are candidates for a targeted weakening.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
Wo={n:np.array(load_original(n),dtype=np.float64) for n in NAMES}
def fwd_h1(W,X):
    x,pre0,h0,pre1,h1,out=policy_forward(W,X); return h1
phases={'far 8-28':(8,28),'near 28-45':(28,45),'turn 60-150':(60,150),'hold 260-500':(260,500)}
Oall=tr['obs']
C={}
for ph,(lo,hi) in phases.items():
    X=Oall[:,lo:hi].reshape(-1,64); h1=fwd_h1(Wo,X); C[ph]=(h1*Wo['W2'][7][None,:])   # per-unit contribution samples
means={ph:C[ph].mean(0) for ph in C}
a7={ph:policy_act(Wo,Oall[:,lo:hi].reshape(-1,64))[:,7].mean() for ph,(lo,hi) in phases.items()}
print('mean a7 per phase (train)',{k:round(v,3) for k,v in a7.items()}, ' b2[7]=%.3f'%Wo['b2'][7])
# units sorted by |far contribution| minus others
far=means['far 8-28']; score=far-0.5*(np.abs(means['turn 60-150'])+np.abs(means['hold 260-500'])+np.abs(means['near 28-45']))
order=np.argsort(-score)[:15]
print('unit | W2[7,k] | mean contribution: far, near, turn, hold | sd in far')
for k in order: print('%3d | %+.3f | %+.3f %+.3f %+.3f %+.3f | %.3f'%(k,Wo['W2'][7,k],far[k],means['near 28-45'][k],means['turn 60-150'][k],means['hold 260-500'][k],C['far 8-28'][:,k].std()))
tot=np.array([means[p].sum() for p in phases]); print('sum of contributions per phase (plus bias):',tot)
# how concentrated: top-10 units' share of the far-phase a7 deviation from its hold level
print('cumulative far contribution of top 10 / 30 selected units:',far[order[:10]].sum().round(3),far[np.argsort(-score)[:30]].sum().round(3))
```