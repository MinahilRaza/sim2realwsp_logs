HYPOTHESIS: The target's 2-step action latency with a half-stiffness servo leaves the policy's strong joint-velocity/acceleration feedback loop lightly damped (period ≈9 steps, |λ|≈0.9 vs period ≈2.5, |λ|≈0.79 in training). The resulting oscillation, together with the halved torque, disrupts the handle turn. Simply doubling the output gain to restore torque would make the loop unstable.

The linearized closed-loop model reproduces the data. Training states give fast modes of period ~2–2.5 (the observed chatter); the target plant gives period ~8.5–9.3 at |λ|≈0.86–0.90 (the observed ~8-step oscillation). Output gain ×1.4 puts ~half the states at the stability edge and ×2 makes 88–96% unstable, so a pure "how strongly it acts" fix is ruled out unless the fast loop is also tamed. Before designing a combined fix I want to know what separates target successes from failures mechanically. The gripper closes in every success and stays open in every failure. If closure happens before the latch releases, it would be a causal ingredient, and the oscillating gripper command would be part of the failure. I'll tabulate, per episode, when the finger width first drops below 0.05/0.04, and the handle angle and hinge at that moment. I'll also compare oscillation amplitude (band-passed action power at periods 6–12) between target successes and failures.

```python
def grip_timing(D,e):
    o=D['obs'][e]; w=o[:,60]-o[:,61]
    r={}
    for thr in [0.05,0.04]:
        idx=np.where((w<thr)&(np.abs(o[:,13])>0.3))[0]
        r[f't_w<{thr}']=idx[0] if len(idx) else -1
        r[f'hq@{thr}']=round(abs(o[idx[0],13]),2) if len(idx) else np.nan
        r[f'hin@{thr}']=round(o[idx[0],6],3) if len(idx) else np.nan
    t1=np.where(o[:,6]>0.1)[0]; r['t_hin>0.1']=t1[0] if len(t1) else -1
    return r
from scipy.signal import butter, filtfilt
bb,ba=butter(3,[2/12/ (0.5), 2/6/(0.5)][::1] if False else [1/12/0.5,1/6/0.5],btype='band')
def osc_power(D,e):
    o=D['obs'][e]; a=D['actions'][e]; m=phase_mask(o[None])['turn'][0]; idx=np.where(m)[0]
    if len(idx)<30: return np.nan
    seg=a[idx[0]:idx[-1]+1]; f=filtfilt(bb,ba,seg,axis=0)
    return np.sqrt((f**2).mean(0))
rows=[]
for name,D,eps in [('tr',tr,range(20)),('tg',tg,range(20))]:
    for e in eps:
        r=grip_timing(D,e); p=osc_power(D,e); r.update(env=name,ep=e,succ=int(D['success'][e]))
        if not np.isscalar(p): r['osc_arm']=round(float(p[:7].mean()),3); r['osc_grip']=round(float(p[7]),3)
        rows.append(r)
print(pd.DataFrame(rows).set_index(['env','ep']).to_string())
```