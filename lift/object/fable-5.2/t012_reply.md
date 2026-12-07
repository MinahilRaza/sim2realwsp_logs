HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the hover drops about 1 cm because (1) the heavier load pulls the policy's finite-gain height feedback down by about 6 mm and (2) the policy reads the wider finger opening on the larger cube and lowers its lift command by a further 3-4 mm, which leaves the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The last run had a labelling bug: the reach phase came out empty because the cube drops about 1 cm onto the table in the first steps, so my "cube has moved" test fired at step 0. That made the separation scores undefined and the tables meaningless. I will fix the phase labels by only looking for cube movement after step 15, then repeat the search for second-layer units that separate carrying from reach and from on-table states in both environments. The output is useful only if some units are on the carry side in nearly all carry states and on the other side in nearly all other states; I will print the best candidates with their activation statistics per phase.

```python
import warnings; warnings.filterwarnings('ignore')

def phases(o):
    E = o.shape[0]
    rest_pos = np.median(o[:, 20:40, 0:3], 1)
    rest = rest_pos[:, 2][:, None]
    dist = np.linalg.norm(o[..., 7:10], axis=-1)
    carry = (o[..., 2] > rest + 0.008) & (dist < 0.035)
    t = np.arange(500)[None, :].repeat(E, 0)
    moved = np.linalg.norm(o[..., 0:3] - rest_pos[:, None, :], axis=-1) > 5e-4
    moved[:, :15] = False
    first_move = np.where(moved.any(1), moved.argmax(1), 500)[:, None]
    reach = (t < first_move)
    ontable = (~carry) & (~reach) & (o[..., 2] < rest + 0.003)
    trans = (~carry) & (~reach) & (~ontable)
    return reach, ontable, trans, carry, first_move[:, 0]

ph_tr = phases(tr['obs']); ph_tg = phases(tg['obs'])
for nm, ph in [('train', ph_tr), ('target', ph_tg)]:
    print(nm, 'steps: reach %d, on-table-after-contact %d, transition %d, carry %d' % tuple(p.sum() for p in ph[:4]))

def unit_table(h_tr, h_tg):
    rows = []
    for u in range(h_tr.shape[-1]):
        c_tr = h_tr[..., u][ph_tr[3]]; c_tg = h_tg[..., u][ph_tg[3]]
        r_tr = h_tr[..., u][ph_tr[0]]; r_tg = h_tg[..., u][ph_tg[0]]
        t_tr = h_tr[..., u][ph_tr[1]]; t_tg = h_tg[..., u][ph_tg[1]]
        sgn = np.sign(c_tr.mean() - np.concatenate([r_tr, t_tr]).mean())
        rows.append(dict(u=u, sgn=sgn, carry_tr=c_tr.mean(), carry_tg=c_tg.mean(), reach_tr=r_tr.mean(), reach_tg=r_tg.mean(), table_tr=t_tr.mean(), table_tg=t_tg.mean(),
                         carry_sd_tr=c_tr.std(), carry_sd_tg=c_tg.std(), reach_sd=r_tr.std(), table_sd_tr=t_tr.std(), table_sd_tg=t_tg.std(),
                         frac_carry_tr=(sgn * c_tr > 0.5).mean(), frac_carry_tg=(sgn * c_tg > 0.5).mean(),
                         wrong_reach=(sgn * np.concatenate([r_tr, r_tg]) > -0.5).mean(), wrong_table_tr=(sgn * t_tr > -0.5).mean(), wrong_table_tg=(sgn * t_tg > -0.5).mean()))
    d = pd.DataFrame(rows)
    d['score'] = np.minimum(d.frac_carry_tr, d.frac_carry_tg) - np.maximum(d.wrong_reach, np.maximum(d.wrong_table_tr, d.wrong_table_tg))
    return d

ut1 = unit_table(h1_tr, h1_tg)
print('\nLayer-1 (h1) units best separating CARRY from reach and on-table:')
print(ut1.sort_values('score', ascending=False).head(14).round(3).to_string(index=False))
ut0 = unit_table(h0_tr, h0_tg)
print('\nLayer-0 (h0) units:')
print(ut0.sort_values('score', ascending=False).head(8).round(3).to_string(index=False))
```