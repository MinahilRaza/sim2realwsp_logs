HYPOTHESIS: The target gripper's command slews about 4x more slowly. Grasps fail because the arm moves on before the fingers close. Releases are delayed by 8–22 steps (training: 4–7), so the still-moving arm carries the carton about 5–15 cm further in −x before it drops. This is marginal in most target successes and fatal in seeds 4 and 17.

The release table quantifies the second problem. In training the fingers open 4–7 steps after the open command, and the carton is released at x ≈ +0.01 to +0.07, well inside the compartment (x ≥ −0.095). In the target the delay is 15–22 steps in most episodes. Even successful episodes release at x ≈ −0.005 to −0.056, close to the edge. Seeds 4 and 17 issue the open command late (x ≈ −0.05 to −0.07) and release at x ≈ −0.17, outside the bin. A robust fix must therefore also make the policy issue the open command earlier, or keep the arm still until the fingers open. To find which input pathways drive the open decision, I will measure by finite differences how the a7 pre-activation and the arm motion respond to each normalised input in the steps around the open command in training. Strong dependence on carton/hand position (x, y) would mean an earlier release can be obtained by shifting what the gripper pathway reads. If the decision is instead driven by velocities or joint states, a different lever is needed.

```python
# a7 pre-activation trajectory around open command and around close command (train)
def out_pre(W,obs):
    x,p0,h0,p1,h1,out=policy_forward(W,obs); return out
pre_open=[];pre_close=[]
for e in range(100):
    t=first_open_after_carry(tr,e)
    if t is not None and 15<t<480: pre_open.append(out_pre(W,tr['obs'][e,t-15:t+6])[:,7])
    if e in closeT: t0=closeT[e]; pre_close.append(out_pre(W,tr['obs'][e,t0-15:t0+6])[:,7])
pre_open=np.array(pre_open); pre_close=np.array(pre_close)
print('a7 pre around OPEN  (t-15..t+5) median:',np.round(np.median(pre_open,0),2))
print('a7 pre around CLOSE (t-15..t+5) median:',np.round(np.median(pre_close,0),2))
# finite-difference sensitivity at release states t-8..t-1 (train)
Ors=np.concatenate([tr['obs'][e,t-8:t] for e in range(100) for t in [first_open_after_carry(tr,e)] if t is not None and 15<t<480])
std=np.sqrt(NORM['obs_var']+NORM['epsilon'])
base=out_pre(W,Ors); bi=intended(np.clip(base,-1,1))
eff=[]
for f in range(64):
    o2=Ors.copy(); o2[:,f]+=0.5*std[f]
    p=out_pre(W,o2); eff.append(((p[:,7]-base[:,7]).mean(), np.linalg.norm((intended(np.clip(p,-1,1))-bi).mean(0))))
eff=np.array(eff)
names=[None]*64
for k,sl in OBS_FIELDS.items():
    for ii,f in enumerate(range(sl.start,sl.stop)): names[f]=f"{k}[{ii}]"
order=np.argsort(-np.abs(eff[:,0]))[:14]
print('top inputs for a7 pre (+0.5 std) at release:',[(names[f],round(eff[f,0],2)) for f in order])
order=np.argsort(-eff[:,1])[:10]
print('top inputs for arm motion at release (cm/step):',[(names[f],round(eff[f,1],3)) for f in order])
```