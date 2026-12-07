HYPOTHESIS: The target handle resists turning so the arm stalls at contact; the policy's push is conditioned on signals that in training co-occur with a yielding lever — joint velocities (the arm moving down) and open fingers (held open by the lever) — so once the arm stalls and the fingers close, the push decays further (a self-reinforcing stall), and the handle never reaches the latch-release angle.

The unit-level analysis shows the deficit is spread over ~40 h1 units, but at the input level it funnels through two feature families: joint_vel (inputs 35–40) and gripper_qpos (60–61), in every one of the top-15 h0 drivers. This matches a "momentum-like" learned rule (keep pushing while moving, fingers open) that fails when the handle resists. I now test input-pathway candidates by counterfactual forward passes: making the policy ignore gripper state (W0 cols 60–63→0), ignore joint_acc (cols 42–48→0), or damp joint_vel sensitivity, plus output-side candidates (scaling push-joint rows of W2, biasing a7 open). For each I measure the push on target turn-phase states and the collateral change of actions on training data per phase. A good candidate restores a large part of the 0.47→1.57 push gap while barely changing training-phase actions.

```python
def variants():
    V={}
    V['orig']={}
    for s in (0.0,0.5):
        w=W['W0'].copy(); w[:,60:64]*=s; V[f'grip_in x{s}']={'W0':w}
    w=W['W0'].copy(); w[:,42:49]*=0; V['acc_in x0']={'W0':w}
    for s in (0.5,0.0):
        w=W['W0'].copy(); w[:,35:42]*=s; V[f'vel_in x{s}']={'W0':w}
    for k in (1.5,2.0,3.0):
        w=W['W2'].copy(); w[:7]*=k; b=W['b2'].copy(); b[:7]*=k; V[f'W2 joints x{k}']={'W2':w,'b2':b}
    for c in (0.5,1.0):
        b=W['b2'].copy(); b[7]-=c; V[f'b2[7] -{c}']={'b2':b}
    return V
phases={'reach(t<40)':lambda O,t: t<40, 'turn':None, 'open(hinge>0.3)':lambda O,t: O[...,6]>0.3}
T=np.arange(500)[None,:].repeat(100,0)
masks_tr={'reach':T<40,'turn':mtr,'open':Otr[...,6]>0.3}
Atr_pred0=policy_act(W,Otr)
res={}
for name,ed in variants().items():
    Wv=dict(W); Wv.update(ed)
    a_tg=policy_act(Wv,Ptg); a_tr_all=policy_act(Wv,Otr)
    row={'push_tg':push(a_tg).mean(), 'a7_tg_turn':a_tg[:,7].mean(), 'sat_j1_tg':(a_tg[:,1]>0.95).mean()}
    for ph,m in masks_tr.items():
        row[f'dA_tr_{ph}']=np.abs(a_tr_all[m]-Atr[m]).mean()
    row['a7_tr_turn']=a_tr_all[mtr][:,7].mean()
    res[name]=row
pd.set_option('display.width',200); print(pd.DataFrame(res).T.round(3))
```