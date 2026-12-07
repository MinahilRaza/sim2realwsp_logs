HYPOTHESIS: in the target environment the gripper, once fully opened (0.040), never closes again regardless of commands — a "stuck-open" gripper fault/dead zone at the open limit — so the policy's habit of opening the fingers wide before hooking the lever leaves it unable to grasp, causing slip failures.

In every target episode where the fingers reached the open limit, hundreds of subsequent 5-step close-command windows produced zero finger motion (min Δg ≈ 0). To confirm that this is a target-specific fault and not normal behaviour at the limit, I'll run the same analysis on the 100 training episodes: how often the fingers reach 0.038+, and whether close commands then move them. If training fingers do close from the open limit while target fingers never do, the environment change is localised to the gripper's closing from the fully open state (e.g. reduced actuator force/ctrl range or a sticking limit).

```python
rows=[]
for e in range(100):
    g=tr['obs'][e,:,60]; a=tr['actions'][e,:,7]; d=np.linalg.norm(tr['obs'][e,:,10:13],axis=1)
    t_open=int(np.argmax(g>=0.038)) if (g>=0.038).any() else -1
    resp=[]
    if t_open>0:
        for t in range(t_open,495):
            if (a[t:t+5]>0.3).all() and g[t]>=0.038: resp.append(g[t+5]-g[t])
    resp=np.array(resp)
    rows.append((e,t_open,len(resp),resp.mean() if len(resp) else np.nan,resp.min() if len(resp) else np.nan, g.max()))
T=pd.DataFrame(rows,columns=['ep','t_fullopen','n_closewin','mean_dg5','min_dg5','gmax'])
print("train eps reaching >=0.038:", (T.t_fullopen>=0).sum(), " of 100; gmax distribution:", np.percentile(T.gmax,[0,25,50,75,100]).round(4))
print(T[T.t_fullopen>=0].round(5).to_string())
# target: gmax distribution
print("target gmax:", np.sort(tg['obs'][:,:,60].max(1)).round(4))
```