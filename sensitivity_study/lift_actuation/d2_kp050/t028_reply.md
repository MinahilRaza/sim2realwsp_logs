HYPOTHESIS: The 2-step action delay (plus halved stiffness) destabilises the policy's fast feedback loops. In training the policy dithers at period 2 (lag-1 action autocorrelation about -0.7, velocity spectrum peaked at Nyquist), using joint_vel/joint_acc as an immediate readout of its last action; in the target the same loop, closed through a 3-step lag, becomes a slow limit-cycle wobble (period about 10-13 steps, lag-6 autocorrelation down to -0.86 on wrist joints 4 and 6). This wobble, together with the early, high grasp, causes low holds, slips and missed grasps.

The autocorrelation analysis shows a qualitative change in the closed-loop behaviour. During hold in training, every arm action alternates sign each step (lag-1 autocorrelation -0.37 to -0.72). In the target the lag-1 autocorrelation is strongly positive (+0.63 to +0.87), with deep negative troughs at lags 5-7 (a4, a6: -0.84 to -0.86), i.e. a sustained oscillation of period about 12 steps (0.6 s). The approach phase shows the same pattern on a0, a4 and a6. The policy's self-feedback through the fast inputs is the likely carrier, so I'll quantify it. On recorded hold and approach states I'll compute the finite-difference Jacobian of each joint action with respect to its own joint_acc, joint_vel and joint_pos inputs. Combined with the measured plant readout (acc ≈ 2.7·a[t-1] in training vs 1.2·a[t-3] in target, plus the velocity terms), that gives the one-step self-loop gain per joint. Strongly negative gains (near -1) on the dithering joints would confirm this loop as the mechanism and locate the input columns to edit.

```python
def own_jac(W, O, field, j, h):
    O1=O.copy(); O1[:,F[field].start+j]+=h; O2=O.copy(); O2[:,F[field].start+j]-=h
    pre1=policy_forward(W,O1)[5]; pre2=policy_forward(W,O2)[5]
    return (pre1-pre2)/(2*h)
def phase_states(d, eps, ph):
    S=[]
    for e in eps:
        o=d['obs'][e].astype(np.float64); z=o[:,2]
        tl=np.argmax(z>0.84) if (z>0.84).any() else 250
        S.append(o[10:tl-20] if ph=='approach' else o[tl+30:])
    return np.concatenate(S)
# unclipped output: use W2 h1 + b2 directly
def pre_out(W,O):
    h1=policy_forward(W,O)[4]; return h1@W['W2'].T+W['b2']
def own_jac_pre(W,O,field,j,h):
    O1=O.copy(); O1[:,F[field].start+j]+=h; O2=O.copy(); O2[:,F[field].start+j]-=h
    return (pre_out(W,O1)-pre_out(W,O2))/(2*h)
rows=[]
for ph in ['approach','hold']:
    S=np.concatenate([phase_states(tr,range(30),ph)])
    for j in range(7):
        Ja=own_jac_pre(Worig,S,'joint_acc',j,0.05)[:,j].mean()
        Jv=own_jac_pre(Worig,S,'joint_vel',j,0.005)[:,j].mean()
        Jq=own_jac_pre(Worig,S,'joint_pos',j,0.002)[:,j].mean()
        # one-step self-loop gain in training plant: acc ~ 2.7 a - 18 v, v ~ 0.088 a, dq ~ 0.0025 a
        G_tr = Ja*(2.7-18*0.088) + Jv*0.088 + Jq*0.0025
        G_tg = Ja*(1.2-12*0.049) + Jv*0.049 + Jq*0.0013
        rows.append((ph,j,Ja,Jv,Jq,G_tr,G_tg, Ja*(2.7-18*0.088), Jv*0.088))
print(pd.DataFrame(rows,columns=['phase','j','da/dacc','da/dv','da/dq(raw only)','G_train','G_target(lag3)','G_tr_acc','G_tr_vel']).round(3).to_string())
```