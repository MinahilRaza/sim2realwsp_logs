
<invoke name="python">
<parameter name="code">import numpy as np
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
pn = [str(s) for s in tg['phase_names']]
def acts(W, obs):
    sh = obs.shape[:-1]
    a = policy_act(W, obs.reshape(-1, 64))
    return np.asarray(a).reshape(*sh, 8)

res = {}
for nm, D in [('target', tg), ('train', tr)]:
    obs = D['obs']; ph = D['phases']
    ao = acts(W_o, obs); ae = acts(W_e, obs)
    res[nm] = (ao, ae)
    # a7 sign flips
    flip = (np.sign(ao[...,7]) != np.sign(ae[...,7]))
    print(f"== {nm}: a7 sign flip frac overall {flip.mean():.3f}; mean|a7 diff| {np.abs(ao[...,7]-ae[...,7]).mean():.3f}")
    # by phase (grasp held / not grasped, placed)
    grasp = ph[...,1]; place = ph[...,4]
    pre = ~grasp & ~place
    for lab, m in [('pre-grasp', pre), ('grasp', grasp), ('placed', place)]:
        if m.sum():
            print(f"   {lab:10s} n={m.sum():6d} flip {flip[m].mean():.3f} |da7| {np.abs(ao[...,7]-ae[...,7])[m].mean():.3f}  arm |a| orig {np.abs(ao[...,:7])[m].mean():.3f} edit {np.abs(ae[...,:7])[m].mean():.3f}")
    # premature close: first step a7>0 with distance
    d = np.linalg.norm(obs[..., 0:3], axis=-1)
    for tag, a in [('orig', ao), ('edit', ae)]:
        firsts = []
        for e in range(obs.shape[0]):
            idx = np.where(a[e,:,7] > 0)[0]
            idx = idx[idx>2]
            if len(idx): firsts.append((idx[0], d[e, idx[0]]))
        if firsts:
            f = np.array(firsts)
            print(f"   {tag}: first a7>0 step median {np.median(f[:,0]):.0f}, |m2e| median {np.median(f[:,1]):.3f}, frac d>0.17: {(f[:,1]>0.17).mean():.2f}")
</parameter>
</invoke>
_placeholder
>
</invoke>
_placeholder>
_placeholder</parameter>
</invoke>
_placeholder>