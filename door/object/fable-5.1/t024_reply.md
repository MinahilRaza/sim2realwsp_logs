HYPOTHESIS: the policy hooks the lever with its rear finger (finger 2) while leaning the hand forward, and in the target the spring's lag puts the hand into a geometry (lower/forward of the handle site) that the policy learned to associate with the grasp/pull phase, so it starts closing the fingers early; the closing rear finger loses its hook on the lever, the hand slides down/off, the push cue collapses and the handle springs back.

The finger regression confirms that the target closure is commanded (dq ≈ −0.00043·a7 − 0.00009 per step with mean a7 = +0.085 vs +0.019 in training, i.e. ~2.5 cm closure over 200 steps), not forced by contact, and ep3 shows the fingers closing from 0.034 to 0.010 while the handle stalls at ~1.07 and the hand slides to 4-5 cm forward/3 cm below the site. In ep19 (success) the hand kept its training-like offset (y +0.02, z −0.013). I will now look at the normalisation constants and value ranges of the relevant inputs (handle_qpos, handle_to_eef, hinge, fingers), and measure how a7 in target turn states responds to candidate interventions: a constant bias on a7 (b2[7]), and amplifying the handle_qpos input column, to see which can keep the gripper open through the turn without disturbing the approach and pull phases in training.

```python
mu,var=NORM['obs_mean'],NORM['obs_var']; sd=np.sqrt(var+NORM['epsilon'])
for i in [6,10,11,12,13,60,61,62,63]:
    print(f"obs[{i}] mean {mu[i]:+.4f} sd {sd[i]:.4f}  train range [{o_tr[:,:,i].min():+.3f},{o_tr[:,:,i].max():+.3f}]  normalized train range [{((o_tr[:,:,i]-mu[i])/sd[i]).min():+.2f},{((o_tr[:,:,i]-mu[i])/sd[i]).max():+.2f}]")
print("clip_obs", NORM['clip_obs'])
W0,b0,W1,b1,W2,b2=[load_original(n) for n in ['W0','b0','W1','b1','W2','b2']]
print("|W0| column norms for obs 13 (hq), 12 (h2e z), 11, 60, 61, 6 (hinge):", [np.linalg.norm(W0[:,i]).round(2) for i in [13,12,11,60,61,6]], " median col norm", np.median(np.linalg.norm(W0,axis=0)).round(2))
# phases masks
appr_tr=(np.linalg.norm(o_tr[:,:,10:13],axis=2)>0.06)&(o_tr[:,:,6]<0.05); pull_tr=(o_tr[:,:,6]>0.1)
def a7_stats(Wd):
    r={}
    for nm,X in [('tg_turn',Xg),('tr_turn',Xt),('tr_appr',o_tr[appr_tr][::5]),('tr_pull',o_tr[pull_tr][::5]),('tg_pull',o_tg[(o_tg[:,:,6]>0.1)])]:
        r[nm]=policy_act(Wd,X)[:,7].mean().round(3)
    return r
print("orig:", a7_stats(W))
for db in [-0.3,-0.5,-0.7]:
    Wd=dict(W); Wd['b2']=W['b2'].copy(); Wd['b2'][7]+=db; print(f"b2[7]{db:+.1f}:", a7_stats(Wd))
```