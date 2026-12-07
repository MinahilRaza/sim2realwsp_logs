HYPOTHESIS: the policy's gripper command during the turn is a near-50/50 sign process that the sign-based, incremental gripper integrates; the target's altered hand/handle geometry (handle lag → hand lower/forward) tips the fraction of "close" steps from 49.6% to 51.4%, which slowly closes the fingers, the rear finger loses its hook on the lever, the hand slides off and the handle springs back.

The gripper model fit (RMSE 0.0015 m) says the finger target moves by 0.2·sign(a7) per step (normalised units, clipped) and the fingers track it with ~0.4/step lag, so only the sign of a7 matters and a small bias in the sign fraction integrates into centimetres of closure over ~200 steps; this explains the slow symmetric closure in the target and the pinning at the open limit in training. I will now compute the fraction of positive a7 per phase (training approach, training turn, target turn, training pull, target pull) under candidate shifts of the a7 output, and the sensitivity of a7 to hinge_qpos and handle_qpos, to see whether a modest shift can keep the fingers open through the turn without reversing the approach-phase closing or the pull-phase grasp.

```python
def p_pos(Wd):
    r={}
    for nm,X in [('tr_appr',o_tr[appr_tr][::3]),('tr_turn',Xt),('tg_turn',Xg),('tr_pull',o_tr[pull_tr][::3]),('tg_pull',o_tg[(o_tg[:,:,6]>0.1)])]:
        r[nm]=(policy_act(Wd,X)[:,7]>0).mean().round(3)
    return r
print("orig p(a7>0):", p_pos(W))
for db in [-0.1,-0.2,-0.3,-0.5]:
    Wd=dict(W); Wd['b2']=W['b2'].copy(); Wd['b2'][7]+=db; print(f"b2[7]{db:+.1f}:", p_pos(Wd))
# a7 std in turn phases
print("a7 std tr_turn/tg_turn:", policy_act(W,Xt)[:,7].std().round(2), policy_act(W,Xg)[:,7].std().round(2))
# sensitivities of a7 and a3 to hinge (obs6) and hq (obs13) and z offset (obs12), on target turn states
for idx,dl in [(6,0.1),(6,0.3),(13,0.3),(13,0.6),(12,-0.01),(12,-0.02),(11,0.01),(11,0.02)]:
    X2=Xg.copy(); X2[:,idx]+=dl; d=(policy_act(W,X2)-ag).mean(0); print(f"tg_turn obs[{idx}] {dl:+}: d a7 {d[7]:+.3f}, d a3 {d[3]:+.3f}, d a1 {d[1]:+.3f}, p(a7>0) {(policy_act(W,X2)[:,7]>0).mean():.3f}")
```