HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 6-7 steps after the policy's state-driven lift/pull begins.

The ramp model itself is accurate in free air (seed 4 matches to about 0.3 mm through the opening). The large validation errors come from contacts: in seed 4 the fingers are pushed closed by the handle while a[7] = -1 (steps 28-40). So the loop should only be evaluated in the closing window. I will start it about 12 steps before the original close onset, with the gripper fully open (c = -1, recorded finger position), and stop at the first predicted contact (q ≤ 0.0115). The arm-schedule marker is the recorded step at which robot0's grip site has risen 1 cm above its height at the close onset. The margin = rise step - predicted contact step, for: training episodes with the training ramp and original weights (reference), target episodes with the target ramp and original weights, and target episodes with edits F1 (δ = 0.3/0.5/0.7), F2 (k = 1.8) and F1 + F2. A good fix should bring the target margin up to the training reference.

```python
def close_onset(Wd, o):
    pa=preact(Wd,o)[:,7]; g=o[:,65]-o[:,66]; to=np.where(g>0.07)[0]
    if len(to)==0: return -1
    for t in range(to[0],480):
        if np.all(pa[t:t+3]>0): return t
    return -1
def window_loop(Wd, obs, r, alpha, t0, qc=0.0115, T=40):
    c=-1.0; q=obs[t0,65]; qd=obs[t0,67]
    for t in range(t0, min(t0+T,499)):
        o=obs[t:t+1].copy(); o[0,65]=q; o[0,66]=-q; o[0,67]=qd; o[0,68]=-qd
        a7=np.asarray(policy_act(Wd,o))[0,7]
        c=np.clip(c+r*np.sign(a7),-1,1); qn=q+alpha*(0.02*(1-c)-q)
        if qn<=qc: return t+1
        qd=(qn-q)/0.05; q=qn
    return -1
def margins(Wd, d, idx, r, alpha):
    out=[]
    for e in idx:
        o=d['obs'][e]; tc=close_onset(W,o)
        if tc<0: out.append((np.nan,np.nan,np.nan)); continue
        t0=max(tc-12,1)
        ct=window_loop(Wd,o,r,alpha,t0)
        z=o[:,56]; rise=np.where(z[tc:]-z[tc]>0.01)[0]; tr_=tc+rise[0] if len(rise) else np.nan
        out.append((tc, ct if ct>0 else np.nan, tr_))
    A=np.array(out,dtype=float); return A
Mtr = margins(W, tr, range(100), 0.211, 0.318)
m_tr = Mtr[:,2]-Mtr[:,1]
print('TRAIN reference: margin rise-contact median %.1f p10 %.1f p90 %.1f ; contact-onset median %.1f'%(np.nanmedian(m_tr),*np.nanpercentile(m_tr,[10,90]), np.nanmedian(Mtr[:,1]-Mtr[:,0])))
cands = {'orig':W, 'F1 d0.3':edit_bias7(W,0.3), 'F1 d0.5':edit_bias7(W,0.5), 'F1 d0.7':edit_bias7(W,0.7), 'F2 k1.8':W18, 'F1 0.5+F2 1.8':edit_bias7(W18,0.5)}
for nm,Wd in cands.items():
    M = margins(Wd, tg, range(20), 0.111, 0.263); m=M[:,2]-M[:,1]
    print('%-14s target margin median %.1f p10 %.1f p90 %.1f ; contact-onset median %.1f'%(nm, np.nanmedian(m),*np.nanpercentile(m,[10,90]), np.nanmedian(M[:,1]-M[:,0])), ' per-ep', np.round(m).astype(float))
```