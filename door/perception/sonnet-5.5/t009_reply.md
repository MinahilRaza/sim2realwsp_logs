HYPOTHESIS: The target's handle_pos sensor reads the true position plus a constant world-frame bias of +0.0098 m in x (plus 2.8 mm white noise). On clean observations the original policy would act differently by a mean of +0.148 on joint 3 and −0.156 on the gripper, which matches the changed behavior.

In the 828 pre-contact samples, the original policy's action on the target observation differs from its action on the reconstructed clean observation by 0.15 to 0.17 rms on joint 3 and the gripper. The mean error is almost all of that, so the bias dominates and the noise is secondary. In the failing episodes the eef stalls with the gripper closed about 1 cm short of the handle in x, and the closed gripper means the policy closes it at the wrong place.

My first edit is the principled one: handle_pos x (input 3) and handle_to_eef x (input 10) both carry the +0.0098 offset. In layer 0, the contribution of the offset is W0[:,j]·0.0098/s_j, which can be subtracted exactly in b0. After saving it I'll evaluate on:
- the pre-contact target reconstruction;
- the corrupted training observations across all phases;
- the clean training observations, as a check for regressions.

I'll also run a causal check on which layer-0 units carry the action error.

```python
import copy
mean_, var_, eps_ = [np.asarray(NORM[k]) for k in ('obs_mean','obs_var','epsilon')] if isinstance(NORM, dict) else (None,None,None)
s_ = np.sqrt(var_ + eps_)
print('obs std (norm) handle_pos', s_[3:6].round(4), 'h2e', s_[10:13].round(4), 'door_to_eef', s_[7:10].round(4), 'clip', NORM['clip_obs'])
W_orig = {k: load_original(k).copy() for k in NAMES}
BX = 0.0098
def make_bias_edit(W, bx=BX, by=0.0, bz=0.0):
    W2 = {k: v.copy() for k,v in W.items()}
    bias = np.array([bx,by,bz])
    for cols in (idx_hp, idx_h2e):
        W2['b0'] = W2['b0'] - (W2['W0'][:, cols] / s_[cols]) @ bias
    return W2
W_B = make_bias_edit(W_orig)
def rms(x): return np.sqrt((x**2).mean(0)).round(3)
# 1) pre-contact target reconstruction
aB = policy_act(W_B, Ot); a_o = policy_act(W_orig, Oc)
print('EDIT B  pre-contact rms err vs intended', rms(aB-a_o), 'mean', (aB-a_o).mean(0).round(3))
print('ORIG    pre-contact rms err vs intended', rms(a_noisy-a_o))
# 2) corrupted train obs, all phases (100 eps), seeded
rng = np.random.default_rng(1)
Otr_all = tr['obs'][:, ::3].reshape(-1,64)
n = rng.normal(0, 0.0028, (len(Otr_all),3)) + np.array([BX,0,0])
Ocor = Otr_all.copy(); Ocor[:,idx_hp]+=n; Ocor[:,idx_h2e]+=n
a_int = policy_act(W_orig, Otr_all)
print('ALL-PHASE corrupted train: orig err', rms(policy_act(W_orig,Ocor)-a_int))
print('ALL-PHASE corrupted train: edit B err', rms(policy_act(W_B,Ocor)-a_int))
# noise only residual (bias removed perfectly)
Ocn = Otr_all.copy(); nn_ = rng.normal(0,0.0028,(len(Otr_all),3)); Ocn[:,idx_hp]+=nn_; Ocn[:,idx_h2e]+=nn_
print('noise-only residual err (floor for any bias-only fix)', rms(policy_act(W_orig,Ocn)-a_int))
# 3) regression on clean training obs
print('clean train obs: edit B vs orig action diff rms', rms(policy_act(W_B,Otr_all)-a_int))
# 4) causal localisation: which layer-0 units carry the bias effect on actions
x0, p0, h0o, p1, h1o, out_o = policy_forward(W_orig, Ot)
_, _, h0c, _, _, out_c = policy_forward(W_orig, Oc)
dh = h0o - h0c
imp = np.abs(dh).mean(0); top = np.argsort(-imp)[:20]
print('top units by |dh0|', top, imp[top].round(3))
def patched_out(k):
    units = np.argsort(-imp)[:k]
    h0p = h0o.copy(); h0p[:,units] = h0c[:,units]
    h1p = np.tanh(h0p @ W_orig['W1'].T + W_orig['b1']); return np.clip(h1p @ W_orig['W2'].T + W_orig['b2'], -1, 1)
for k in [5,10,20,40,80,256]:
    print(k, 'units patched -> remaining rms err', rms(patched_out(k) - np.clip(out_c,-1,1)))
```