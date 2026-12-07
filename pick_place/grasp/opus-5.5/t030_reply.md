HYPOTHESIS: The target gripper's command ramp is ~3.05x slower, while the policy coordinates the arm with the fingers on the assumption of a fast gripper. Recalibrating its finger-velocity sensor (fix A) helps the vertical "wait" but does not by itself stop the horizontal carry from starting early.

In the quasi-static hold check, fix A halves premature carry and lift commands (carry 0.32 → 0.13, lift 0.27 → 0.16, median dz -12 → -22 mm/step). But the policy chatters period-2 in dy (±30-60 mm/step on alternate steps), so single-state readings are noisy, and the earlier swap test showed qvel mainly gates the vertical lift, not the carry. Before designing a stronger or complementary fix, I want to know whether "act less strongly with the arm while the gripper is in transition" is feasible at all. That depends on whether arm outputs are mostly saturated (pre-clip |z| > 1) around the grasp; if so, row scaling cannot slow the arm. I'll measure pre-clip arm output magnitudes by phase in training and target. I'll also check, at training grasp onsets, which input groups switch on the carry (dy), using a two-step-averaged intent to remove the chatter.

```python
def preclip(Wt,obs): return policy_forward(Wt,obs)[5]
ob=O_tr.reshape(-1,64); z=preclip(W_orig,ob); lab=phase_label(tr['phases']).ravel()
for L,nm in enumerate(['pre','grasped','carry','placed']):
    m=lab==L; print(nm,'frac |z|>1 per joint', (np.abs(z[m,:7])>1).mean(0).round(2), 'median |z|', np.median(np.abs(z[m,:7]),0).round(2))
# carry trigger attribution with 2-step averaged intent, at grasp onset +1/+2 vs states at -4/-3
def avg_intent(Wt, O, e, t):
    d,_=intent_of(O[e,[t,t+1]],Wt); return d.mean(0)
res=[]
for e in range(100):
    g=tr['phase_first_step'][e,1]
    if g<8: continue
    t=g+1; tb=g-4
    base=avg_intent(W_orig,O_tr,e,t); before=avg_intent(W_orig,O_tr,e,tb)
    r={'e':e,'dy_now':base[1],'dy_before':before[1]}
    for k,v in F.items():
        ob2=O_tr[e,[t,t+1]].copy(); ob2[:,v]=O_tr[e,[tb,tb+1]][:,v]
        d,_=intent_of(ob2); r[k]=d.mean(0)[1]-base[1]
    res.append(r)
dfr=pd.DataFrame(res); print('n',len(dfr)); print(dfr.mean().round(1).to_string())
```