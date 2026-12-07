HYPOTHESIS: The target cubes are ~0.25 cm larger per half-side (2.4-2.5 cm vs 2.0-2.2 cm) and ~1.6x heavier, so (1) the wider/asymmetric finger readings while holding feed an untrained common-mode finger direction that suppresses the lift command and, with the heavier payload and the lower hang of the cube, lets the held cube sag below 0.84 m, and (2) the policy's deterministic lateral steady-state offset along the finger axis (~1.5 cm in some episodes) that an 8 cm opening tolerated for 4.2 cm cubes now causes top collisions for 4.9 cm rotated cubes.

The last run confirmed that edit F is saved and equals the stored copy, and showed its behaviour on two off-nominal state classes: on "empty-closed" states (gripper closed on nothing, as after a miss) F shifts a7 upward (a7<0 fraction 0.54 -> 0.42), because the opening-based gate goes negative when the fingers close beyond hold width; on "partial-open far" states the gripper decision is unchanged. The empty-closed shift is a possible regression for recovery after a missed grasp, so before finalising I need to check it on the actual recorded recovery segments (target eps 6, 16, 18 re-opened after top collisions; training failures with re-grasps) and find out which component of F (gate shift vs lateral compression vs g2c gain) causes it. If F still produces net opening (sign-integrated a7 negative) over the recorded re-open segments, the recovery logic is preserved and F stays; if not, I will consider a weaker or differently anchored gate. I will reload the data and weight variants (best_1 = A+B+D, best_3 = F) and compare a7 along those segments.

```python
import numpy as np, os, shutil
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
otr, atr = tr['obs'], tr['actions']; otg, atg = tg['obs'], tg['actions']
W_orig = {n: load_original(n) for n in NAMES}
def Wfrom(d):
    W = dict(W_orig); 
    for n in ['W0','b0']:
        p = f'/work/{d}/{n}.npy'
        if os.path.exists(p): W[n] = np.load(p)
    return W
W_b1, W_b2, W_b3 = Wfrom('best_1'), Wfrom('best_2'), Wfrom('best_3')
W_cur = current_weights()
print('cur==best_3:', all(np.allclose(W_cur[n], W_b3[n]) for n in NAMES))
def acts(W, obs):
    return policy_act(W, obs.reshape(-1,60)).reshape(obs.shape[0], obs.shape[1], 8)
# half opening and gate
def halfopen(o): return (o[...,56]-o[...,57])/2
# identify re-open segments: steps where recorded a7<0 after gripper was closed (halfopen<0.03) and before any lift
def segments(o, a, ep):
    ho = halfopen(o[ep]); cz = o[ep,:,2]
    closed = ho < 0.03
    reopen = (a[ep,:,7] < 0) & closed & (cz < 0.83)
    return np.where(reopen)[0]
for name,o,a,eps in [('target',otg,atg,[2,6,16,18,10,15]),('train',otr,atr,[i for i in range(100) if not tr['success'][i]])]:
    A_o, A_1, A_3 = acts(W_orig,o[eps]), acts(W_b1,o[eps]), acts(W_b3,o[eps])
    for k,ep in enumerate(eps):
        idx = segments(o,a,ep)
        if len(idx)==0: 
            print(name, ep, 'no reopen steps'); continue
        # contiguous blocks
        blocks = np.split(idx, np.where(np.diff(idx)>1)[0]+1)
        s = f'{name} ep{ep:3d} succ={int(tr["success"][ep]) if name=="train" else int(tg["success"][ep])} reopen steps={len(idx)} blocks={[(b[0],b[-1]) for b in blocks[:4]]}'
        # over a window from first reopen to +30 steps: sign-integrated a7
        w = slice(idx[0], min(500, idx[0]+40))
        s += f' | sum sign a7 [{idx[0]}:{idx[0]+40}] orig {np.sign(A_o[k,w,7]).sum():+.0f} b1 {np.sign(A_1[k,w,7]).sum():+.0f} F {np.sign(A_3[k,w,7]).sum():+.0f}'
        s += f' | a7 mean on reopen steps orig {A_o[k,idx,7].mean():+.2f} b1 {A_1[k,idx,7].mean():+.2f} F {A_3[k,idx,7].mean():+.2f} frac<0 F {(A_3[k,idx,7]<0).mean():.2f}'
        print(s)
```