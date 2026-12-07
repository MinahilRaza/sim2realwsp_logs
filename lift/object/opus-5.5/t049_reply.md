HYPOTHESIS: The target cube is larger and much heavier. Its extra payload torque makes the arm sag during carry, and the network's reaction to the larger cube's sensor readings lowers the carry height further. Several target episodes end near the 0.84 m threshold; ep2 fails separately from an approach collision.

The full 7-joint equilibrium model fits the kinematics well (R² ≥ 0.97 for eef pose and cube position). It predicts much smaller rises than the 1-D raise: E1 3.5 mm (5th–95th pct 3.0–4.6), E2 5.1 mm (4.3–6.7) in target. These agree with my earlier 0.44 cm note, so the 1-D minimum-norm raise overstated the gain and I discard it. With E1, ep10 and ep15 would end around 0.842; with E2, around 0.843–0.844. Both margins are thin. The model also implies the load alone explains only about 3.5 mm of the roughly 10 mm observed sag. The other ~6 mm must come from the network reading the larger cube differently. To check that, I will decompose each matched pair's carry-height gap with the same 7-D equilibrium model, into:
1. the load (dA);
2. the network's response to non-arm inputs that differ because of the cube size: finger positions, gripper-to-cube offset with the matching cube position, cube orientation, finger velocities.

Each group's effect = the action change when the target value is replaced by the training twin's carry value, propagated through −M⁻¹. If load plus perception terms add up to the observed eef-height gap, the model is validated. The largest perception term then names the pathway the remaining fix should address.

```python
O_tr, O_tg = tr['obs'], tg['obs']
print('g2c == cube-eef ?', np.abs(O_tr[0,100,7:10] - (O_tr[0,100,0:3]-O_tr[0,100,45:48])).max(), ' g2c == eef-cube ?', np.abs(O_tr[0,100,7:10] - (O_tr[0,100,45:48]-O_tr[0,100,0:3])).max())
h1tr,_ = run(orig, O_tr); h1tg,_ = run(orig, O_tg)
def carry_sel(O, h, e):
    s_ = np.arange(250,451); return s_[(h[e,s_,125] > 0.9) & (O[e,s_,2] > 0.83)]
gp, gv, g2c_ = OBS_FIELDS['gripper_qpos'], OBS_FIELDS['gripper_qvel'], OBS_FIELDS['gripper_to_cube_pos']
def Mmat(Oe):
    M = np.zeros((7,7))
    for j_ in range(7):
        dqv = np.zeros(7); dqv[j_] = hq
        M[:, j_] = (np.asarray(policy_forward(orig, move_obs(Oe, dqv))[5])[:,:7].mean(0) - np.asarray(policy_forward(orig, move_obs(Oe, -dqv))[5])[:,:7].mean(0))/(2*hq)
    return M
rows_ = []
for e in range(20):
    sg = carry_sel(O_tg, h1tg, e); st2 = carry_sel(O_tr, h1tr, e)
    if len(sg) < 50 or len(st2) < 50: continue
    Og_ = O_tg[e, sg]; Ot_ = O_tr[e, st2]; tw = Ot_.mean(0)
    M = Mmat(Og_); Minv = np.linalg.inv(M)
    a_base = np.asarray(policy_forward(orig, Og_)[5])[:,:7].mean(0)
    def eff(mod):
        O2 = Og_.copy(); mod(O2); da_ = np.asarray(policy_forward(orig, O2)[5])[:,:7].mean(0) - a_base
        return (Jk[2] @ (-Minv @ da_))*1000   # mm: how much higher the carry would sit if the net saw the train-like value
    def m_fing(O2): O2[:, gp] = tw[gp]
    def m_fvel(O2): O2[:, gv] = tw[gv]
    def m_off(O2):
        if (O_tr[0,100,7:10] - (O_tr[0,100,0:3]-O_tr[0,100,45:48])).__abs__().max() < 1e-4: off = tw[0:3]-tw[45:48]; O2[:, g2c_] = off
        else: off = tw[0:3]-tw[45:48]; O2[:, g2c_] = -off
        O2[:, 0:3] = O2[:, 45:48] + off
    def m_cq(O2): O2[:, fcq] = tw[fcq]
    def m_all(O2): m_fing(O2); m_fvel(O2); m_off(O2); m_cq(O2)
    load_sag = (Jk[2] @ (Minv @ dA))*1000
    obs_gap = (Og_[:,47].mean() - Ot_[:,47].mean())*1000
    rows_.append([e, obs_gap, load_sag, eff(m_fing), eff(m_fvel), eff(m_off), eff(m_cq), eff(m_all)])
R_ = np.array(rows_)
print('cols: ep, observed eef gap tg-tr (mm), load sag (mm), +finger qpos, +finger qvel, +offset, +cube quat, +all non-arm  (mm rise if train-like)')
print(np.round(R_,1))
print('median', np.round(np.median(R_,0),1))
print('model gap (load + -all) median %.1f vs observed %.1f' % (np.median(R_[:,2]-R_[:,7]), np.median(R_[:,1])))
```