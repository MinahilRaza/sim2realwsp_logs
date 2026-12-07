HYPOTHESIS: The target cube is larger and much heavier. With the grasp mode on, its extra payload torque makes the arm sag (the policy has only proportional height feedback), leaving episodes near the 0.84 m threshold. Separately, the larger cube footprint makes open fingers land on the cube top in rotated approaches; this caused ep2's failure.

ep2 is a different failure mode. During the approach (gripper rotated about −30° to the cube), the fingers touch the cube top. The cube tilts 6–13° and the policy closes at 3.2 cm above the cube centre; in its training twin it closes at 1.0 cm. It then loops through failed regrasps for 400 steps with a 2 cm lateral offset and never lifts. All 9 training failures are drops after lifting (max cube z 0.852–0.871), so this never-lift mode appears only in the target. It is a geometric consequence of the bigger cube (footprint 49 mm vs 42 mm) and is hard to fix by weight edits without a simulator. I will treat it as residual risk. For the main cause I now need per-episode predictions, not averages. For each episode's carry steps (t 250–450), I will run a consistent raise counterfactual. The cube and eef z are shifted by δ, the joints move along the minimum-norm Jz direction, and cos/sin are updated. From this I get each episode's own height-feedback gain. I then solve for the new equilibrium height when E1's or E2's feedforward is added, and the predicted final cube z. E2 is supported if every target episode that held the cube is predicted above 0.84 m with a few mm margin, and the training predictions only rise.

```python
fs = OBS_FIELDS
jp, jc, js_ = fs['joint_pos'], fs['joint_pos_cos'], fs['joint_pos_sin']
def raise_obs(O, dlt):
    O2 = O.copy()
    dq = Jz * dlt / (Jz @ Jz)
    q = O2[..., jp] + dq
    O2[..., jp] = q; O2[..., jc] = np.cos(q); O2[..., js_] = np.sin(q)
    O2[..., 2] += dlt; O2[..., 47] += dlt
    return O2
def lift_of(Wd, O):
    _,_,_,_,_,out_ = policy_forward(Wd, O.reshape(-1,60)); return (np.asarray(out_)[:,:7] @ Jz).reshape(O.shape[:-1])
deltas = np.linspace(-0.02, 0.02, 21)
Fadd = {'E1': Jz @ dA, 'E2': Jz @ dA * s_fac}
pred = {}
for env, D_ in [('train',tr),('target',tg)]:
    O = D_['obs']; h1o,_ = run(orig, O)
    rows_ = []
    for e in range(O.shape[0]):
        sel_ = np.arange(250, 451)
        sel_ = sel_[(h1o[e, sel_, 125] > 0.9) & (O[e, sel_, 2] > 0.83)]
        if len(sel_) < 50: rows_.append((e, np.nan, np.nan, np.nan, np.nan)); continue
        Oe = O[e, sel_]
        L = np.array([lift_of(orig, raise_obs(Oe, d_)).mean() for d_ in deltas])
        k_e = -np.polyfit(deltas[8:13], L[8:13], 1)[0]   # local gain per metre
        sh = {}
        for nm_, F in Fadd.items():   # solve L(d) = L(0) - F on the scan (monotone interp)
            tgt_ = L[10] - F
            sh[nm_] = np.interp(-tgt_, -L, deltas) if np.all(np.diff(L) < 0) else F / k_e
        rows_.append((e, k_e/100, sh['E1']*1000, sh['E2']*1000, O[e,-1,2]))
    pred[env] = np.array(rows_, float)
for env in ['target','train']:
    P_ = pred[env]; ok = ~np.isnan(P_[:,1])
    print(env, 'n carry eps', ok.sum(), '| gain per cm mean %.3f [%.3f-%.3f]' % (np.nanmean(P_[:,1]), np.nanmin(P_[:,1]), np.nanmax(P_[:,1])),
          '| rise mm E1 %.1f [%.1f-%.1f]  E2 %.1f [%.1f-%.1f]' % (np.nanmean(P_[:,2]), np.nanmin(P_[:,2]), np.nanmax(P_[:,2]), np.nanmean(P_[:,3]), np.nanmin(P_[:,3]), np.nanmax(P_[:,3])))
P_ = pred['target']
for r_ in P_:
    print(f'  tg ep{int(r_[0]):2d} gain/cm {r_[1]:.3f} rise E1 {r_[2]:4.1f}mm E2 {r_[3]:4.1f}mm final z {r_[4]:.4f} -> E1 {r_[4]+r_[2]/1000:.4f} E2 {r_[4]+r_[3]/1000:.4f}')
Ptr = pred['train']; okt = ~np.isnan(Ptr[:,1])
for nm_, c_ in [('orig',None),('E1',2),('E2',3)]:
    fz_ = Ptr[okt,4] + (0 if c_ is None else Ptr[okt,c_]/1000)
    fzg = P_[~np.isnan(P_[:,1]),4] + (0 if c_ is None else P_[~np.isnan(P_[:,1]),c_]/1000)
    print(nm_, 'train held-eps final z <0.84: %d/%d, min %.4f' % ((fz_<0.84).sum(), okt.sum(), fz_.min()), '| target: %d/%d, min %.4f' % ((fzg<0.84).sum(), len(fzg), fzg.min()))
```