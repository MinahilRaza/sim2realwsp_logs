HYPOTHESIS: The carton rests about 1.84 cm lower in the target (centre z 0.8624 vs 0.8809, while x, y and rotation are identical), most likely because it is a shorter or scaled carton. The policy's learned grasp height and lift timing are therefore mismatched.

Across all 20 matched seeds, the carton's x/y and orientation are identical to training. Only z differs: -2.55 cm at step 0 (the spawn) and -1.84 cm once it has settled. Possible explanations are a shorter carton (half-height 6.2 vs 8.1 cm if it sits on the floor at 0.80), a sunken bin floor, or a pure observation offset. To separate them I'll look at four things. First, the settling trajectory of the carton z over the first steps. Second, whether milk_to_eef_pos agrees with the R^T(milk_pos - eef_pos) computed from the logged absolute fields; a z-bias on milk_pos alone would show up as a mismatch. Third, the hand-to-carton geometry at grasp onset in both environments. Fourth, the gripper opening at grasp, which reflects the carton width.

```python
from scipy.spatial.transform import Rotation as Rot
def rel_check(d, e, t):
    o = d['obs'][e]; R = Rot.from_quat(o[t-1, S['eef_quat']]).as_matrix()
    pred = R.T @ (o[t-1, S['milk_pos']] - o[t-1, S['eef_pos']])
    return pred, o[t, S['milk_to_eef_pos']]
for d,name,e in [(tr,'tr',idx_tr[0]),(tg,'tg',0)]:
    print(name, 'milk z first steps', np.round(d['obs'][e,:8,9],4))
    for t in [10,60,120]:
        p,o = rel_check(d,e,t); print('  t',t,'pred',np.round(p,4),'obs',np.round(o,4))
# geometry at grasp onset
def grasp_geom(d, es):
    out=[]
    for e in es:
        g = d['phase_first_step'][e,1]
        if g<0: continue
        o = d['obs'][e, g+1]
        out.append(np.r_[o[S['eef_pos']]-o[S['milk_pos']], o[S['eef_pos']][2], o[S['milk_pos']][2], o[S['gripper_qpos']]])
    return np.array(out)
gtr = grasp_geom(tr, range(100)); gtg = grasp_geom(tg, range(20))
print('train grasp: eef-milk xyz, eef z, milk z, grip q  mean', np.round(gtr.mean(0),4), 'std', np.round(gtr.std(0),4))
print('target grasp mean', np.round(gtg.mean(0),4), 'std', np.round(gtg.std(0),4))
print(np.round(gtg,4))
```