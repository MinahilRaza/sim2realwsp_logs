HYPOTHESIS: A constant 3-step action delay is the main cause: it turns the near bang-bang policy's one-step chatter into a 13-18-step limit cycle that shakes the arm and, through the velocity inputs, makes the delayed gripper command open; the stiffer controller (kp about 75) is a secondary factor, and a change in cube friction is neither shown nor excluded.

The finger closing profile after an effective close command is the same in both environments (-1.4, -5.4, -10.9, -17.5 mm against -1.6, -5.6, -11.1, -17.3), so the gripper actuator is unchanged. The slip result remains open: in windows with the command closed throughout, the target median is 0.98 mm against 0.33 mm per second, but those target windows come from only 4 episodes (per-episode 0.98, 1.17, 0.36, 0.22 against a training 10-90% range of 0.08-0.77) and have larger grasp offsets, and with part-open commands the gap is 4-6 times while the arm moves 3 times faster. Shaking and friction are confounded in these data, so I cannot claim either, and I state it as a risk. With the gripper command in 0-27% of static lifted target states still asking to open, some position-dependent drops are expected to remain even with a calm arm. I make no change to the gripper row, because none of these observations identifies a fix that would not be a patch. The last run verifies the saved edit and reports final margins.

```python
Ws=current_weights(); W0all={k:load_original(k) for k in Ws}
print('tensors changed:',[k for k in Ws if np.abs(Ws[k]-W0all[k]).max()>0])
print('row 7 of W2, b2 unchanged:',np.abs(Ws['W2'][7]-W0all['W2'][7]).max(),abs(Ws['b2'][7]-W0all['b2'][7]))
print('row gains applied',np.round(Ws['W2'][:7].ravel()[np.abs(W0all['W2'][:7]).ravel()>1e-6][:1],3), np.round((Ws['b2'][:7]/W0all['b2'][:7]),3))
r=[]
for nm,dd in (('train',tr),('target',te)):
    for ph in ('approach','near','lifted'):
        v=[]
        for o,g,_ in states(dd,ph,60,23):
            K,Kv,Ka=gains(Ws,o,g,False); S_=closed(K,Kv,Ka,75,3); v.append((rho_osc(S_),rho(S_)))
        v=np.array(v); print(nm,ph,'osc rho med/p90/max',np.round([np.median(v[:,0]),np.percentile(v[:,0],90),v[:,0].max()],3),'full rho med/max',np.round([np.median(v[:,1]),v[:,1].max()],3))
for ph in ('near','lifted'):
    for kp,d in ((50,0),(50,3),(75,4),(100,3)):
        v=[]
        for o,g,_ in states(tr,ph,30,23):
            K,Kv,Ka=gains(Ws,o,g,False); v.append(rho(closed(K,Kv,Ka,kp,d)))
        print('final edit',ph,'kp',kp,'d',d,'full rho med/max',np.round([np.median(v),np.max(v)],3))
open('/work/notes.md','a').write('\nRun 15-16: finger closing unchanged; slip gap (friction vs shaking) unresolved (4 closed target episodes). Submitted edit = best_1 (row scaling W2/b2 rows 0-6).\n')
```