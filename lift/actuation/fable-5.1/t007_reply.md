HYPOTHESIS: the policy's grasp timing is tuned to the training arm speed — it starts closing while still ~2 cm above the cube, anticipating that the fast descent will continue during closing; in the slower target arm the descent is not completed, so the fingers close on the cube's top edge (partial grasp, cube hangs ~2 cm low and often ends below the 4 cm threshold) or miss it entirely (ep 4).

In target ep 2 the fingers closed with the grip site 2.3 cm above the cube centre; the cube was lifted but hangs 2.2 cm below the eef, which the policy holds at z≈0.86, so the cube sits at 0.836–0.839, just below the success height. In ep 4 the fingers closed 2.5 cm above the cube and missed it completely, then the policy lifted, reopened and never recovered. To confirm this is systematic, I now measure, for all 20 matched pairs, the gripper-to-cube height and eef descent velocity at the moment the close command is issued and at the moment the fingers actually reach the cube width, plus the eef–cube z offset during the holding phase. If the target closes at the same height but with less remaining descent, the cause is the anticipation mismatch; the fix should make the policy keep descending/wait longer before closing (e.g. make the close decision depend less on descent velocity, or shift its height trigger lower) or command a higher hold height.

```python
def grasp_stats(d, i):
    o=d['obs'][i]; a=d['actions'][i]
    t_close = next((t for t in range(40,499) if a[t,7]>0.5 and a[t+1,7]>0.5), -1)
    q=o[:,56]
    t_fing = next((t for t in range(t_close,500) if q[t]<0.03), -1) if t_close>=0 else -1
    vz = (o[t_close,47]-o[t_close-5,47])/5 if t_close>=5 else np.nan
    hold = o[300:,47]-o[300:,2]
    return t_close, o[t_close,9], o[t_close,47], vz, t_fing, (o[t_fing,9] if t_fing>=0 else np.nan), (o[t_fing,47]-o[t_close,47] if t_fing>=0 else np.nan), hold.mean(), o[300:,2].mean()
print('ep | t_close g2cz eefz vz(m/step) | t_fing g2cz_at_fing descent_during_close | hold eef-cube z, cube z (train // target)')
for i in range(20):
    s1=grasp_stats(tr,i); s2=grasp_stats(tg,i)
    print(i, np.round(s1,3), '//', np.round(s2,3))
```