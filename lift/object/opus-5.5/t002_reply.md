HYPOTHESIS: unknown. The target environment degrades performance only moderately (17/20 vs 19/20 on matched seeds), and the returns are lower and more variable (e.g. ep 1: 289 vs 414; ep 2: 109 vs 418).

The policy still succeeds most of the time in the target environment, but some episodes lose a lot of return. That suggests either a slower lift or drops during the episode. Next I will compare matched episodes over time: when the cube is first lifted, whether it is dropped afterwards, and the gripper finger positions while holding. I will also look at reach time and the first steps' joint motion for the same action, to spot dynamics differences. A difference in how a given action moves the joints, or in how the cube behaves, would point to the changed physics.

```python
def summarize(D, idx):
    rows=[]
    for e in idx:
        o=D['obs'][e]; a=D['actions'][e]; s=D['is_success'][e]
        cz=o[:,2]; d=np.linalg.norm(o[:,7:10],axis=1); gq=o[:,56:58]
        first_lift = np.argmax(s) if s.any() else -1
        # count drops: transitions from lifted to not lifted
        drops = np.sum(s[:-1] & ~s[1:])
        reach = np.argmax(d<0.02) if (d<0.02).any() else -1
        close = np.argmax(a[:,7]>0) if (a[:,7]>0).any() else -1
        rows.append(dict(ep=e, reach=reach, close=close, lift=first_lift, drops=drops, frac_lift=s.mean().round(2),
                         final_z=cz[-1].round(3), maxz=cz.max().round(3), gq_end=(gq[-1,0]-gq[-1,1]).round(4), succ=D['success'][e]))
    return pd.DataFrame(rows)
st=summarize(tr, range(20)); sg=summarize(tg, range(20))
print(pd.concat([st.add_prefix('tr_'), sg.add_prefix('tg_')],axis=1).to_string())
```