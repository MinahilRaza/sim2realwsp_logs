HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so approach velocities are ~0.72× training; the velocity-driven gripper-close decision fires early/high, and the premature half-closed fingers topple or miss the carton.

The edit moves most target commits into the training height band (dz 0.04–0.07 m: eps 3,6,7,8,12,13,17,18 and 11), and the training commit heights are unchanged (median 0.057→0.055). Two episodes (10 and 15) still commit at the same early step (t≈55–60) at dz ≈ 0.11–0.12 m with lateral error only ~1.3 cm, so another cue drives the close there; ep2 is also still early (0.089 at t=48). I will now dissect ep10 and ep15 around the commit: trajectory of dz, joint velocities (scaled), and the a7 pre-activation of the original vs edited network, and do a group-swap attribution (replace each observation group with a value from a geometrically matched non-committing training state) to find which input group pushes pre7 positive. If the velocity hypothesis is complete, the swap of joint_vel should be what matters; if acc or gripper state dominates in these episodes, I need to decide whether a second rescaling is justified.

```python
def pre7(Wd, obs):
    return policy_forward(Wd, obs.reshape(-1,64))[-2 -1 +0] if False else (policy_forward(Wd, obs.reshape(-1,64))[-2] @ Wd['W2'].T + Wd['b2'])[:,7]

groups = {'rel_pos':slice(0,3),'rel_quat':slice(3,7),'milk_pos':slice(7,10),'milk_quat':slice(10,14),
          'joint_pos':slice(14,21),'jp_cos':slice(21,28),'jp_sin':slice(28,35),'joint_vel':slice(35,42),
          'joint_acc':slice(42,49),'eef_pos':slice(49,52),'eef_quat':slice(52,56),'eef_quat_site':slice(56,60),
          'grip_qpos':slice(60,62),'grip_qvel':slice(62,64)}
# training pre-descent states: dz in [0.09,0.14], dxy<0.025, original a7<0 (not committing)
trobs = tr['obs']; dz_tr = trobs[:,:,51]-trobs[:,:,9]; dxy_tr = np.linalg.norm(trobs[:,:,49:51]-trobs[:,:,7:9],axis=-1)
mask = (dz_tr>0.09)&(dz_tr<0.14)&(dxy_tr<0.025)&(a_tr_o[:,:,7]<0)
pool = trobs[mask]; print('pool size', pool.shape[0], 'orig P(close) in pool region incl. closes:', ((dz_tr>0.09)&(dz_tr<0.14)&(dxy_tr<0.025)&(a_tr_o[:,:,7]>0)).sum()/((dz_tr>0.09)&(dz_tr<0.14)&(dxy_tr<0.025)).sum())
# nearest pool states in geometry (dz, dxy, milk xy)
def nearest_pool(o, n=20):
    key = np.r_[o[51]-o[9], np.linalg.norm(o[49:51]-o[7:9]), o[7:9]]
    pk = np.c_[pool[:,51]-pool[:,9], np.linalg.norm(pool[:,49:51]-pool[:,7:9],axis=1), pool[:,7:9]]
    d = np.linalg.norm((pk-key)/np.array([0.02,0.01,0.05,0.05]),axis=1)
    return pool[np.argsort(d)[:n]]

for e,t in [(10,60),(15,55),(2,48)]:
    o = tg['obs'][e,t]
    base_o = pre7(Wo, o)[0]; base_e = pre7(W, o)[0]
    print(f'\n== target ep{e} t={t}: pre7 orig {base_o:.2f} edited {base_e:.2f}; dz={o[51]-o[9]:.3f} dxy={np.linalg.norm(o[49:51]-o[7:9]):.3f}')
    P = nearest_pool(o)
    print('  nearest train pool: pre7 edited mean %.2f (orig %.2f)'%(pre7(W,P).mean(), pre7(Wo,P).mean()))
    for g,s in groups.items():
        oo = np.repeat(o[None],len(P),0); oo[:,s] = P[:,s]
        print(f'  swap {g:14s}: pre7 edited -> {pre7(W,oo).mean():+.2f}  (orig -> {pre7(Wo,oo).mean():+.2f})')
```