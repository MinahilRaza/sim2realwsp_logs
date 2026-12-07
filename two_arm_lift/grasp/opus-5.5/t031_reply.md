HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 6-7 steps after the policy's state-driven lift/pull begins.

Notes are saved. Now the offline check. Over each recorded target episode I run a gripper-only semi-closed loop. The arm and pot observations are the recorded ones, while robot0's finger qpos/qvel come from the fitted target ramp model, driven by the a[7] the (possibly edited) network outputs on those modified observations. The fingers are clamped once they reach the handle half-width, about 0.0115 m. First I validate the loop: with the original weights it should reproduce the recorded target finger trajectory up to contact, and with the training ramp parameters on training episodes it should reproduce training. Then I compute the predicted contact step against the recorded onset of robot0's grip-site rise (a marker of the arm schedule). This gives a margin for the original policy, F1 (δ = 0.3, 0.5, 0.7), F2 (k = 1.8) and combinations. A fix passes if the target contact moves to at least the training-like 3-5 steps before the arm rise.

```python
def edit_bias7(Wd, delta):
    W2_={n:Wd[n].copy() for n in Wd}; W2_['b2']=W2_['b2'].copy(); W2_['b2'][7]+=delta; return W2_
def gripper_loop(Wd, obs, r, alpha, qc=0.0115, T=120):
    o=obs[:T].copy(); c=0.0; q=o[0,65]; qd=0.0; contact=-1; qs_hist=[]
    a7s=[]
    for t in range(T):
        o[t,65]=q; o[t,66]=-q; o[t,67]=qd; o[t,68]=-qd
        a = np.asarray(policy_act(Wd, o[t:t+1]))[0]; a7s.append(a[7])
        c=np.clip(c+r*np.sign(a[7]),-1,1); qs=0.02*(1-c)
        qn = q + alpha*(qs-q)
        if qn<=qc and q>qc-1e-9 and contact<0 and t>5: contact=t+1
        if contact>=0 and qn<qc: qn=qc
        qd=(qn-q)/0.05; q=qn; qs_hist.append(q)
    return np.array(qs_hist), contact, np.array(a7s)
# validation: original weights, target model on target episodes (compare to recorded finger q before contact)
errs=[]
for e in range(20):
    qh,ct,_ = gripper_loop(W, tg['obs'][e], 0.111, 0.263, T=60)
    rec = tg['obs'][e,1:61,65]
    # compare up to recorded first contact (q <0.013) 
    m = np.where(rec<0.0125)[0]; n = m[0] if len(m) else 60
    errs.append(np.abs(qh[:n]-rec[:n]).max())
print('target validation max err per episode (m):', np.round(errs,4))
errs=[]
for e in range(20):
    qh,ct,_ = gripper_loop(W, tr['obs'][e], 0.211, 0.318, T=60)
    rec = tr['obs'][e,1:61,65]; m=np.where(rec<0.0125)[0]; n=m[0] if len(m) else 60
    errs.append(np.abs(qh[:n]-rec[:n]).max())
print('train validation max err per episode (m):', np.round(errs,4))
```