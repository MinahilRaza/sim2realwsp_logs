HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasp fails because the finger-velocity brake sees only a third of the trained closing speed (E1 restores it). Release is delayed by about 10–15 extra steps because the integrated gripper command must first unwind from "fully closed"; this is a secondary risk of roughly 10–15%.

The a7 decomposition shows that the release decision is not a separable pathway. The decline before release is spread over about 20–40 hidden units: the top 10 explain only 52% of it, and the main ones (150, 132, 121) are the same "holding" units whose rise produces the close command at grasp. A unit-level shift toward earlier opening would therefore also delay grasps, as the bias shift did. I will treat release as secondary and first make sure E1 really fixes the grasp step by step, not just on average. For each target closing window, I will roll the fitted grip-site model (Δeef = M·0.05·a + N·Δeef_prev, run open-loop on the recorded observations) from the close command to the moment the fingers would reach the carton (~14 steps in target). I compare the predicted hand drift under the original policy and under E1, and also against the actual drift during training closings. If E1 keeps the drift near the training level (about 1–2 cm), the arm waits. If drift stays large in some episodes, the brake is insufficient there and I need a larger k or a different pathway.

```python
Nmat=C[7:10].T  # 3x3 momentum part
def drift(Wx,o,a_rec=None,n=16):
    acts=policy_act(Wx,o[:n]); d=np.zeros(3); tot=np.zeros(3); traj=[]
    for t in range(n):
        d=M@(0.05*np.clip(acts[t,:7],-1,1))+Nmat@d; tot=tot+d; traj.append(tot.copy())
    return np.array(traj)*100
print('target closing windows: predicted cumulative hand drift (cm) at +8 and +14 after close cmd')
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    o=tg['obs'][i,t0:t0+16]; g=o[:,60]-o[:,61]
    if g[0]<0.075: continue
    d0=drift(W,o); d1=drift(WE1,o)
    print(f" s{tg['seed'][i]:2d} succ{int(tg['success'][i])} orig +8 {np.round(d0[8],1)} +14 {np.round(d0[14],1)} | E1 +8 {np.round(d1[8],1)} +14 {np.round(d1[14],1)}")
# train reference: actual hand displacement from close cmd to contact (closing end) and predicted
dd=[]
for e,t0 in closeT.items():
    o=tr['obs'][e]; g=o[:,60]-o[:,61]
    if g[t0]<0.075: continue
    dd.append((o[t0+7,49:52]-o[t0,49:52])*100)
print('train actual hand displacement over 7 steps of closing, mean',np.round(np.mean(dd,0),1),'mean |.|',np.round(np.mean(np.linalg.norm(dd,axis=1)),1))
```