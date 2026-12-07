HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's anticipatory close, which does not depend on carton height, now lands within 2 cm of the carton top (the gable). Both environments show that this zone gives poor grasps.

The cost analysis shows there are no truly idle units. Replacing any one layer-0 unit by its mean changes arm actions by about 0.006 on average, with a 99th percentile of 0.15–0.2. The layer-1 unit 82 costs 0.007 mean and 0.07 at p99. So every repurposed layer-0 unit adds collateral change, and the carton-y unit (222) is not needed: after a grasp, lifting lowers s = ez − (2·mz − 0.80) automatically, and once the carton is released in the target bin the fingers should be open anyway.

I will therefore build a leaner single-condition height gate (layer-0 unit 88 → layer-1 unit 82 → gripper) and evaluate it with one common set of metrics against the contact latch WB. The metrics are:
- arm collateral change by phase,
- gripper command flips by phase,
- the hand-minus-top s at which each variant allows closing before the first grasp, in both environments.

For the gate to be confirmed, essentially all pre-grasp closing should move to s < s0 in both environments, with near-zero change once the carton is held.

```python
m0_all = h0_.mean(0); m1_all = h1_.mean(0)
def build_gate1(Wbase, s0=-0.02, K=8.0, u=88, v=82, beta=400.0, A=3.0):
    Wn = {k: np.array(val, dtype=np.float64).copy() for k,val in Wbase.items()}
    Wn['b1'] = Wn['b1'] + Wn['W1'][:,u]*m0_all[u]          # fold unit u's mean contribution
    Wn['b2'] = Wn['b2'] + Wn['W2'][:,v]*m1_all[v]          # fold unit v's mean contribution
    Wn['W0'][u,:] = 0.0                                     # u: hand height above carton top, s = ez - (2 mz - 0.80)
    Wn['W0'][u,iez] = beta*sdv_[iez]; Wn['W0'][u,imz] = -2*beta*sdv_[imz]
    Wn['b0'][u] = beta*(mean_[iez] - 2*mean_[imz] + 0.80 - s0)
    Wn['W1'][:,u] = 0.0; Wn['W1'][v,:] = 0.0; Wn['W1'][v,u] = A; Wn['b1'][v] = 0.0
    Wn['W2'][:,v] = 0.0; Wn['W2'][7,v] = -K/2; Wn['b2'][7] += -K/2
    return Wn
# phase masks
def masks(ph):
    E_=ph.shape[0]; pre=np.zeros(ph.shape[:2],bool); post=np.zeros_like(pre)
    for e in range(E_):
        fg = ph[e,:,1].argmax() if ph[e,:,1].any() else 500; pre[e,:fg]=True
        fp = ph[e,:,4].argmax() if ph[e,:,4].any() else 500; post[e,fp:]=True
    held = ph[:,:,1]|ph[:,:,2]|ph[:,:,3]
    return pre.ravel(), (held&~post.reshape(held.shape)).ravel(), post.ravel()
Mtr = masks(tr['phases']); Mtg = masks(tg['phases'])
S_all = allX[:,iez]-(2*allX[:,imz]-0.80); ntr_=50000
def evaluate(Wn, label):
    a_ = np.clip(policy_forward(Wn, allX)[-1],-1,1); d = np.abs(a_-base_a)
    res=[label]
    for nm,sl_,M in [('tr',slice(0,ntr_),Mtr),('tg',slice(ntr_,None),Mtg)]:
        dd=d[sl_]; g0_=base_a[sl_,7]; g1_=a_[sl_,7]; S=S_all[sl_]
        for mn,m in zip(['pre','held','post'],M):
            res.append(f'{nm}-{mn}: arm {dd[m,:7].mean():.4f}/{np.percentile(dd[m,:7].max(1),99):.3f} gflip {np.mean(np.sign(g0_[m])!=np.sign(g1_[m]))*100:.1f}%')
        pc = M[0]&(g1_>0); po = M[0]&(g0_>0)
        res.append(f'{nm} pre-grasp close cmds: orig {po.sum()} (s>-0.015: {(po&(S>-0.015)).sum()}) -> new {pc.sum()} (s>-0.015: {(pc&(S>-0.015)).sum()}, s>{-0.02}: {(pc&(S>-0.02)).sum()})')
    print('\n  '.join(res))
cands = {'G1 s0=-.015 K8': build_gate1(Worig,-0.015,8.0), 'G1 s0=-.02 K8': build_gate1(Worig,-0.02,8.0),
         'G1 s0=-.02 K3.5': build_gate1(Worig,-0.02,3.5), 'WA2b': WA2b, 'WB': WB}
for k_,Wn in cands.items(): evaluate(Wn,k_)
```