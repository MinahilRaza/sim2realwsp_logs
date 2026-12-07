HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's descent is open-loop and distributed across many units, while its lateral alignment is feedback-driven. The gripper therefore reaches bar/rim height about 10 steps early, still 4-9 cm inboard, and the open fingers land on the bar and rim. The lower pot bottom also shrinks the lift margin.

The unit decomposition shows that descent and lift are carried by the same layer-1 units, which flip sign between phases (e.g. units 52, 153, 88, 232). Scaling a "descent group" is therefore not a clean lever. The simplest consistent lever for "descend less / hold higher" is an extra upward command: a joint-space bias along each arm's Cartesian-up direction (pseudo-inverse Jacobian at approach configurations). It would slow the approach descent (more time for lateral alignment) and raise the hold height (restoring the pot-bottom margin).

Before building it I need two checks. First, whether approach actions are clipped at ±1, which would swallow a bias. Second, how constant the joint "up" direction is across approach, lift and hold configurations. If saturation is low and the up direction is consistent (cosine > 0.9), a constant output-bias edit is mechanically sound and I can test its effect on alignment in the surrogate.

```python
def up_dir(obs, r):
    qs=slice(19,26) if r==0 else slice(69,76); P=P0 if r==0 else P1
    U=[]
    for q in obs[:,qs]:
        J=jac(q,P); u=np.linalg.pinv(J)@np.array([0,0,1,0,0,0]); U.append(u)
    return np.array(U)
for r in (0,1):
    ua=up_dir(Sa[::5],r); ul=up_dir(Sl[::3],r); uh=up_dir(Sh[::3],r)
    m=ua.mean(0); mn=m/np.linalg.norm(m)
    cos=lambda U: (U@mn)/np.linalg.norm(U,axis=1)
    print('robot',r,'up dir (rad per m) approach mean',m.round(2),'|cos| approach',cos(ua).min().round(3),'lift',cos(ul).min().round(3),np.median(cos(ul)).round(3),'hold',cos(uh).min().round(3),np.median(cos(uh)).round(3))
    print('   norms approach/lift/hold', np.linalg.norm(ua,axis=1).mean().round(2), np.linalg.norm(ul,axis=1).mean().round(2), np.linalg.norm(uh,axis=1).mean().round(2))
    rows=slice(0,7) if r==0 else slice(8,15)
    print('   approach saturation per joint', (np.abs(policy_act(Wt,Sa)[:,rows])>0.999).mean(0).round(2))
    print('   target-stall saturation', (np.abs(policy_act(Wt,Ss)[:,rows])>0.999).mean(0).round(2), ' hold sat', (np.abs(policy_act(Wt,Sh)[:,rows])>0.999).mean(0).round(2))
```