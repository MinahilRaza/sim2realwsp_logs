HYPOTHESIS: The target carton is about 3.7 cm shorter (resting centre 0.862 vs 0.881 m; same width; same floor, since tipped cartons rest at the same height 0.838 m in both). The policy descends to roughly the same absolute hand height as in training (eef_z about 0.92–0.93) and closes there, which is at or above the shorter carton's top (about 0.925), so the fingers close on air or clip the top edge.

The failure traces confirm the mechanism. In seeds 1, 4 and 35 the hand reaches eef_z 0.923–0.928 at t100–110, as in training. Relative to the carton centre that is 6 cm instead of 4.6 cm, and the fingers then close fully (fq 0.002–0.007) or tip the carton. Next I need to know which inputs the policy uses to decide how far to descend and when to close: the absolute hand height (eef_pos z, joint angles) or the relative carton position (milk_to_eef z, milk_pos z). I will fit a data model mapping joint-target actions to eef motion. I will then compare commanded vertical velocity and gripper command on pre-grasp target observations under three counterfactuals: the carton-height inputs shifted back to training values, eef_z shifted alone, and joints left unchanged. If the carton-related inputs barely change the descent command, the policy is height-absolute, and the fix must make the policy perceive the hand as higher (or the carton top as where it really is).

```python
# data model: eef displacement per step vs commanded joint delta (approach phase, training)
X=[];Y=[]
for i in range(100):
    g=tr['phase_first_step'][i,1]; g = g if g>0 else 150
    for t in range(30, min(g,200)):
        X.append(0.05*Oa[i,t,:7]); Y.append(Oo[i,t+1,49:52]-Oo[i,t,49:52])
X=np.array(X);Y=np.array(Y)
Jm,res,_,_=np.linalg.lstsq(np.c_[X,np.ones(len(X))],Y,rcond=None)
pred=np.c_[X,np.ones(len(X))]@Jm
print('R2 per axis', 1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0))
Jz=Jm[:7,2]; print('Jz', Jz.round(3))
W=current_weights()
def vz(obs): a=policy_act(W,obs); return (0.05*a[...,:7])@Jm[:7,:]+Jm[7], a[...,7]
# pre-grasp approach frames in target: steps 70..(first grasp or 130), horizontal dist <4cm
fr=[]
for i in range(20):
    g=tg['phase_first_step'][i,1]; g=g if g>0 else 130
    for t in range(60,min(g,130)):
        o=To[i,t]
        if np.linalg.norm(o[49:51]-o[7:9])<0.04: fr.append(o)
fr=np.array(fr); print('n frames',len(fr))
def cf(obs,dz_milk=0.0,dz_eef=0.0):
    o=obs.copy()
    o[:,9]+=dz_milk; o[:,51]+=dz_eef
    q=o[:,52:56]; R=Rr.from_quat(q).as_matrix()
    d=np.einsum('nji,j->ni',R,np.array([0,0,dz_milk-dz_eef]))
    o[:,0:3]+=d
    return o
v0,g0=vz(fr)
for name,kw in [('milk up +1.85cm',dict(dz_milk=0.0185)),('milk down -1.85cm',dict(dz_milk=-0.0185)),('eef up +3cm (eef_pos+rel only)',dict(dz_eef=0.03)),('eef down -3cm',dict(dz_eef=-0.03))]:
    v1,g1=vz(cf(fr,**kw))
    print(f"{name:32s} mean vz {v0[:,2].mean()*1000:.2f}->{v1[:,2].mean()*1000:.2f} mm/step  grip {g0.mean():+.2f}->{g1.mean():+.2f}")
notes='''# NOTES (restart at run 41)
## Diagnosis
- Step-0 obs identical in train/target except milk_pos z: target 0.8595 vs 0.885 (spawn); rest 0.8624 vs 0.8809 (-1.85cm).
- milk_to_eef consistent with milk_pos-eef in both -> physical, not sensor corruption.
- Finger opening while grasped same (~0.022 each) -> same width. Tipped carton z same (0.838) -> same floor.
- => target carton SHORTER (~12.5cm vs 16cm; half-height 6.2 vs 8.1cm). Top at ~0.925 vs 0.961.
- Policy descends to ~same absolute eef_z (0.92-0.93) as in training, closes there -> at/above short carton top -> closes on air (fq->0.004) or tips carton. Seeds 1,4,35,39 fail this way.
- Target successes grasp at rel z 0.027-0.038 (eef_z~0.89), train grasp rel 0.052 (eef_z 0.932).
'''
open('/work/notes.md','w').write(notes)
```