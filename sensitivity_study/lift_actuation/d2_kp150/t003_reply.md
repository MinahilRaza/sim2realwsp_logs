HYPOTHESIS: The target differs in dynamics or actuation (arm reaches faster, gripper response differs), not in sensing or initial states; the exact parameter is not yet known.

Initial observations are identical in all 20 matched episodes and differ from step 1 on, in both the arm (joint velocity by up to 0.088 rad/s) and the gripper (finger position by up to 1.35 mm). The target arm reaches the cube 4-16 steps earlier. Failures mix never-lifted cases (cube reaches 0.82-0.83 m) with lifts that end in drops, where the gripper is fully open at the end (0.08). I will now compare step-1 responses to the identical first action per joint, then the free-space response (velocity reached per unit commanded action) for the arm and the opening and closing speed for the fingers. A uniform arm velocity ratio would point to gain or damping, a per-joint pattern to inertia or friction or delay, and finger differences to gripper actuator or finger friction.

```python
A = OBS_FIELDS
ms = tg['seed']
print('step-0 action (mean over 20):', np.round(tg['actions'][:,0].mean(0),2))
dq_tr = m[:,1,10:17]-m[:,0,10:17]; dq_tg = tgo[:,1,10:17]-tgo[:,0,10:17]
jv_tr = m[:,1,31:38]; jv_tg = tgo[:,1,31:38]
print('joint displ step1 train ', np.round(dq_tr.mean(0),4)); print('joint displ step1 target', np.round(dq_tg.mean(0),4))
print('ratio', np.round(dq_tg.mean(0)/dq_tr.mean(0),3), 'ratio of vel', np.round(jv_tg.mean(0)/jv_tr.mean(0),3))
print('joint vel step1 train ', np.round(jv_tr.mean(0),3)); print('joint vel step1 target', np.round(jv_tg.mean(0),3))
fg_tr = m[:,1,56:58]-m[:,0,56:58]; fg_tg = tgo[:,1,56:58]-tgo[:,0,56:58]
print('finger displ step1 train ', np.round(fg_tr.mean(0),5), ' target ', np.round(fg_tg.mean(0),5), 'a7', tg['actions'][:,0,7].mean())
print('finger vel t1 train', np.round(m[:,1,58:60].mean(0),4), 'target', np.round(tgo[:,1,58:60].mean(0),4))
# mean trajectories of matched episodes, first 110 steps
np.set_printoptions(linewidth=200, suppress=True)
print('\nt | eefz tr tgt | gap (finger opening) tr tgt | a7 tr tgt | |dq| per step tr tgt')
for t in list(range(0,30,3))+list(range(30,130,5)):
    wtr = m[:,t,56]-m[:,t,57]; wtg = tgo[:,t,56]-tgo[:,t,57]
    dqt = lambda o: np.linalg.norm(o[:,t+1,10:17]-o[:,t,10:17],axis=1).mean()
    print('%3d | %.4f %.4f | %.4f %.4f | %5.2f %5.2f | %.4f %.4f'%(t, m[:,t,47].mean(), tgo[:,t,47].mean(), wtr.mean(), wtg.mean(),
          tr['actions'][ms][:,t,7].mean(), tg['actions'][:,t,7].mean(), dqt(m), dqt(tgo)))
# realised displacement vs commanded action in the reach phase (first 60 steps): regress dq(t+k) on action
print('\nrealised displacement over 3 steps after a step with |a_i|>0.5, per joint, t in 5..60: mean dq/(0.05*sum a)')
def resp(o, a, i):
    num=0.;den=0.
    for e in range(o.shape[0]):
        for t in range(5,60):
            num += o[e,t+3,10+i]-o[e,t,10+i]; den += 0.05*a[e,t:t+3,i].sum()
    return num, den
for i in range(7):
    n1,d1 = resp(m, tr['actions'][ms].astype(float), i); n2,d2 = resp(tgo, tg['actions'].astype(float), i)
    print('joint',i,'train displ %.3f cmd %.3f'%(n1,d1),' target displ %.3f cmd %.3f'%(n2,d2), ' |cmd| tr %.2f tgt %.2f'%(np.abs(tr['actions'][ms][:,5:60,i]).mean(), np.abs(tg['actions'][:,5:60,i]).mean()))
```