HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the hover drops about 1 cm because (1) the heavier load pulls the policy's finite-gain height feedback down by about 6 mm and (2) the policy reads the wider finger opening on the larger cube and lowers its lift command by a further 3-4 mm, which leaves the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The finger-reading test confirms the second contribution. Widening the finger half-opening reading by 3.5 mm lowers the lift command by 0.015-0.019 (1.3-1.6 mm of height), and the target's hold opening is about 6.8 mm wider per side on average, which gives about 3.5 mm. Together with the 5.8 mm from load this predicts 9.3 mm against 10 mm observed, so the hover deficit is accounted for. Every target episode sits at a mean lift command of 0.076-0.099 regardless of its height, as expected for a load equilibrium, and the lowest hovers are the diagonal grasps with 6.9 cm opening (episodes 0, 8, 10) and the grasps where the cube sits low in the fingers (episode 1). The fix should therefore add lift effort while the cube is carried. To do that without disturbing the reach and grasp, I need a signal inside the network that says "the cube is in the gripper and off the table". I will now label recorded states by phase (reach, grasp on table, carrying) and search the second hidden layer for units that separate carrying from everything else cleanly in both environments. If such units exist with saturated, opposite values in the two conditions, a load feedforward can be attached to them through the output weights of the lifting joints.

```python
def phases(o):
    E = o.shape[0]
    rest = np.median(o[:, 20:40, 2], 1)[:, None]
    dist = np.linalg.norm(o[..., 7:10], axis=-1)
    carry = (o[..., 2] > rest + 0.008) & (dist < 0.035)
    t = np.arange(500)[None, :].repeat(E, 0)
    moved = np.linalg.norm(o[..., 0:3] - np.median(o[:, 20:40, 0:3], 1)[:, None, :], axis=-1) > 5e-4
    first_move = np.where(moved.any(1), moved.argmax(1), 500)[:, None]
    reach = (t < first_move) & (t >= 0)
    ontable = (~carry) & (~reach) & (o[..., 2] < rest + 0.003)      # after first contact, cube on table
    trans = (~carry) & (~reach) & (~ontable)
    return reach, ontable, trans, carry

ph_tr = phases(tr['obs']); ph_tg = phases(tg['obs'])
for nm, ph in [('train', ph_tr), ('target', ph_tg)]:
    print(nm, 'steps: reach %d, on-table-after-contact %d, transition %d, carry %d' % tuple(p.sum() for p in ph))

def hidden(Wd, obs):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, obs.reshape(-1, 60))
    return h0.reshape(obs.shape[:-1] + (-1,)), h1.reshape(obs.shape[:-1] + (-1,)), out.reshape(obs.shape[:-1] + (-1,))

h0_tr, h1_tr, out_tr = hidden(W, tr['obs']); h0_tg, h1_tg, out_tg = hidden(W, tg['obs'])

def unit_table(h_tr, h_tg):
    rows = []
    for u in range(h_tr.shape[-1]):
        c_tr = h_tr[..., u][ph_tr[3]]; c_tg = h_tg[..., u][ph_tg[3]]
        r_tr = h_tr[..., u][ph_tr[0]]; r_tg = h_tg[..., u][ph_tg[0]]
        t_tr = h_tr[..., u][ph_tr[1]]; t_tg = h_tg[..., u][ph_tg[1]]
        sgn = np.sign(c_tr.mean())
        rows.append(dict(u=u, carry_tr=c_tr.mean(), carry_tg=c_tg.mean(), reach_tr=r_tr.mean(), reach_tg=r_tg.mean(), table_tr=t_tr.mean(), table_tg=t_tg.mean(),
                         carry_sd_tr=c_tr.std(), carry_sd_tg=c_tg.std(), reach_sd=r_tr.std(), table_sd_tr=t_tr.std(), table_sd_tg=t_tg.std(),
                         # fraction of states on the 'carry side' (sign) in each phase
                         frac_carry_tr=(sgn * c_tr > 0.5).mean(), frac_carry_tg=(sgn * c_tg > 0.5).mean(),
                         frac_reach=(sgn * np.concatenate([r_tr, r_tg]) > -0.5).mean(), frac_table=(sgn * np.concatenate([t_tr, t_tg]) > -0.5).mean()))
    return pd.DataFrame(rows)

ut1 = unit_table(h1_tr, h1_tg)
ut1['score'] = np.minimum(ut1.frac_carry_tr, ut1.frac_carry_tg) - np.maximum(ut1.frac_reach, ut1.frac_table)
print('\nLayer-1 (h1) units best separating CARRY from reach and on-table (score = min frac carry-side - max frac wrong-side):')
print(ut1.sort_values('score', ascending=False).head(15).round(3).to_string(index=False))
ut0 = unit_table(h0_tr, h0_tg)
ut0['score'] = np.minimum(ut0.frac_carry_tr, ut0.frac_carry_tg) - np.maximum(ut0.frac_reach, ut0.frac_table)
print('\nLayer-0 (h0) units:')
print(ut0.sort_values('score', ascending=False).head(10).round(3).to_string(index=False))
```