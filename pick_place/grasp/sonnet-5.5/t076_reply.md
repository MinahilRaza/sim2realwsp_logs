HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing takes about 14 steps instead of about 6. The policy starts the carry on cues that do not depend on the fingers (not the gap: changing it from 0.079 to 0.045 barely changes the carry drive), most likely the hand reaching its grasp pose or the arm settling. In the target those cues fire long before the fingers reach the carton.

The gap counterfactual rules out the gap as the trigger. In premature-carry states the finger-axis carry drive stays at −0.17 to −0.26 cm/step whatever gap I insert, even slightly stronger with a wide gap. Early-closing states show no carry at any gap. Setting finger velocity to 0 strengthens the carry somewhat, consistent with a weak velocity brake. So the trigger is something else that changes between early closing (+1..+5) and premature carry (+6..+14). To find it, I will swap input groups between paired states of the same episode. For each early-carry failure (seeds 0, 9, 10, 14, 18) I take the state at t0+10 and replace one group at a time with its value at t0+3: joint velocities/accelerations, carton-relative pose, absolute positions, joint angles, orientations, and gripper. The group whose swap removes the carry drive is the trigger. If it is the carton-relative pose or joint velocities, i.e. "hand arrived and settled", the policy's arrival is out of step with the slow gripper and anticipation of the close command is the right fix. If it is something else, I will rethink.

```python
groups={'jvel+acc':list(range(35,49)),'milk_to_eef':list(range(0,7)),'abs pos (milk,eef)':list(range(7,10))+list(range(49,52)),
        'joints (pos,cos,sin)':list(range(14,35)),'quats (milk,eef,site)':list(range(10,14))+list(range(52,60)),'gripper':list(range(60,64))}
pairsA=[];pairsB=[]
for i in range(20):
    if tg['seed'][i] not in [0,9,10,14,18]: continue
    t0=first_close(tg,i); o=tg['obs'][i]
    for dt in [8,10,12]:
        pairsA.append(o[t0+dt]); pairsB.append(o[t0+3])
PA=np.array(pairsA); PB=np.array(pairsB)
print('carry state (t0+8..12):',np.round(gframe_motion(W,PA),3),' early state (t0+3):',np.round(gframe_motion(W,PB),3))
for g,cols in groups.items():
    X=PA.copy(); X[:,cols]=PB[:,cols]
    print(f" swap {g:24s} from early into carry state -> {np.round(gframe_motion(W,X),3)}")
for g,cols in groups.items():
    X=PB.copy(); X[:,cols]=PA[:,cols]
    print(f" swap {g:24s} from carry into early state -> {np.round(gframe_motion(W,X),3)}")
```