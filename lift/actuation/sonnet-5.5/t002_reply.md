HYPOTHESIS: unknown

The target success rate is 80% against 91% in training, and the returns are lower. Even successful target episodes score below their matched training episodes (about 380 vs 415), so the policy is slower or less precise there, not only failing outright. Next I'll read edit_rules.json and compare matched episodes over time: when the first lift happens, and how the observation fields and the action-to-motion relationship differ (joint delta per action, velocities, gripper behaviour).

```python
import json
print(open('/data/edit_rules.json').read()[:2000])
O_tr, A_tr, R_tr = tr['obs'], tr['actions'], tr['rewards']
O_tg, A_tg, R_tg = tg['obs'], tg['actions'], tg['rewards']
# first time lifted
def first_lift(S):
    out=[]
    for e in range(S.shape[0]):
        w=np.where(S[e])[0]; out.append(w[0] if len(w) else -1)
    return np.array(out)
print("train first lift (0-19):", first_lift(tr['is_success'][:20]))
print("target first lift:", first_lift(tg['is_success']))
# step 0 obs differences
d0 = O_tg[:,0]-O_tr[:20,0]
print("max abs step0 obs diff per field:")
for k,s in OBS_FIELDS.items(): print(k, np.abs(d0[:,s]).max().round(5))
# mean abs difference over time per field
for k,s in OBS_FIELDS.items():
    print(k, [np.abs(O_tg[:,t,s]-O_tr[:20,t,s]).mean().round(4) for t in (5,20,50,100,200,400)])
# action diffs
for t in (0,5,20,50,100,200,400):
    print(t, np.abs(A_tg[:,t]-A_tr[:20,t]).mean(0).round(3))
```