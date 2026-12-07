HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity feedback too strong for the target arm, mostly on joints 2–6 that carry the delay-sensitive mode. That gives lightly damped oscillation, slower posture correction, null-space drift, and a stall at the latch. Reading those joints' velocities at half strength restores the training closed-loop dynamics with only a small side effect on the gripper.

The gripper is a self-regulating loop. Its command rises with finger opening (∂a7/∂width ≈ +19 per m on every turn state), so it settles where the command averages zero, and a command bias Δ shifts the equilibrium width by about −Δ/19 m. F1's +0.39 bias would narrow the fingers by ~2 cm onto the lever, which changes a3 by ~0.45, a large and untested change. Variants scaling only joints 2/3–6 shift the bias by +0.09–0.16 (≈5–8 mm), where arm actions change little. Joint 0's velocity barely participates in the delay-sensitive mode (5–11%) but is the gripper's main velocity cue, so leaving it unscaled is physically justified, and joint 1 is mostly saturated. I'll now compare the final candidates across the training plant, the target plant and plant variations (delay 1–3, kp 20–35): A = velocity j2–6 ×0.5, B = velocity+acc j2–6 ×0.5, C = all velocity+acc ×0.5. Alongside I'll report the predicted gripper-width shift and per-phase action changes on recorded training and target states.

```python
def model_eval_plants(vel_j, acc_j, alpha=0.5, cvec=[1]*7):
    avv=np.ones(7); avv[vel_j]=alpha; aav=np.ones(7); aav[acc_j]=alpha; r={}
    for pn,kp,kd,d in plants:
        e1=closed_loop_eigs3(Kq,Kv,Ka*aav[None,None,:],kp,kd,d,cvec,avvec=avv); s1=summarize2(e1)
        r[pn]=f"{s1['fast_med']:.2f}/{s1['fast_p90']:.2f} τ{slow_tc(e1)[0]:.0f}"
    return r
final={'orig':([],[]),'A vel j2-6':([2,3,4,5,6],[]),'B vel+acc j2-6':([2,3,4,5,6],[2,3,4,5,6]),'C vel+acc all':(list(range(7)),list(range(7)))}
rows=[]
for nm,(vj,aj) in final.items():
    r=model_eval_plants(vj,aj); r['cand']=nm
    if nm!='orig':
        W_=variant(vj,aj); g=grip_check(Worig,W_,tr,okeps)
        r['grip Δmean turn']=round(g['turn'][2]-g['turn'][1],3); r['eq width shift (mm)']=round(-(g['turn'][2]-g['turn'][1])/19.3*1000,1)
    rows.append(r)
print(pd.DataFrame(rows).set_index('cand').to_string())
for nm in ['A vel j2-6','B vel+acc j2-6']:
    vj,aj=final[nm]; W_=variant(vj,aj)
    for name,D,eps in [('train',tr,list(range(100))),('target',tg,list(range(20)))]:
        pc=phase_change(Worig,W_,D,eps); print(nm,name,{k:v[:7].mean().round(3) for k,v in pc.items()},' grip',{k:v[7].round(3) for k,v in pc.items()})
```