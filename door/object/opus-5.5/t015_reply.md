HYPOTHESIS: Gripper–handle contact transmits less tangential force in the target (lower friction), so the fingers slide off the lever during turning and pulling. The handle stalls near 1 rad and the door is never pulled open.

The gripper is not driven by a sign-integrator, and finger opening doesn't track the current a7 either. In ep 0 the fingers close steadily (0.042 → 0.004 m over 18 steps) while a7 alternates around a small positive mean. That looks like a target set by a7 and followed with a lag, or an integrator of a7's value. I'll regress the finger opening change on the current opening and a7 (and a few lags) over free-space steps, to get the gripper's response law. That matters for whether a gripper-output edit (closing harder) can increase grip force. A good fit to Δg = −k·(g − g*(a7)) means a position target; a fit to Δg ∝ a7 alone means an integrator.

```python
rows=[]
for e in range(100):
    T = first[e] if e<20 else 40
    g=O_tr[e,:,60]-O_tr[e,:,61]
    for t in range(2,T-1):
        rows.append([g[t+1]-g[t], g[t], A_tr[e,t,7], A_tr[e,t-1,7], A_tr[e,t-2,7], O_tr[e,t,62]-O_tr[e,t,63]])
R=np.array(rows)
from sklearn.linear_model import LinearRegression
for cols,nm in [([1,2],'g,a7'),([1,2,3,4],'g,a7,lags'),([1,2,3,4,5],'g,a7,lags,gvel')]:
    lr=LinearRegression().fit(R[:,cols],R[:,0]); print(nm,'R2 %.3f'%lr.score(R[:,cols],R[:,0]),'coef',lr.coef_.round(4),'icpt %.4f'%lr.intercept_)
# steady state: if a7 const +1/-1 what is g? look at runs of consecutive same-sign actions across all data
print('a7 dist free space', np.percentile(R[:,2],[5,25,50,75,95]).round(2))
```