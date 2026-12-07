HYPOTHESIS: The only target difference is the corrupted carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm white noise, in milk_pos and, rotated by the gripper orientation, in milk_to_eef_pos). The bias, not the noise, drives the failures. Edit B fixes it at the input where it enters.

The bias effect is spread across the first layer rather than concentrated in a few units. The top 10 units carry only 15% of the activation change, and correcting even the 40 most affected units leaves a third of the action error (0.033 pre-grasp). Removing the bias where it enters, in the input pathways of milk_to_eef_pos and milk_pos, is therefore the right level for the fix. A unit-subset fix (alternative C) is clearly worse. Now I'll test how robust B is when conditions vary from what I measured:
- the real bias is 20% smaller or larger, rotated by ±20°, or has a ±3 mm z component;
- the Taylor expansion point is moved (mean pre-grasp orientation instead of grasp onset);
- the worst-case episodes, via the per-episode distribution of residual action error.

If B degrades gracefully, with the residual roughly proportional to the bias mismatch and still far below the uncorrected 0.095, the fix is robust rather than tuned.

```python
def resid(Wd, O, m=pre):
    d = np.abs(act(Wd, O)-A0); return d[m][:,:7].mean().round(4), d[near][:,:7].mean().round(4)
def rotz(v, deg):
    c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg)); return np.array([c*v[0]-s*v[1], s*v[0]+c*v[1], v[2]])
cases = {'nominal b':bvec, '0.8 b':0.8*bvec, '1.2 b':1.2*bvec, 'rot +20':rotz(bvec,20), 'rot -20':rotz(bvec,-20), 'z +3mm':bvec+[0,0,0.003], 'zero bias (train env)':np.zeros(3)}
rows=[]
for nm, bt in cases.items():
    Op = perturb(Otr, bt)
    rows.append((nm, *resid(W_orig,Op), *resid(WA,Op), *resid(WB,Op)))
print(pd.DataFrame(rows, columns=['true bias','orig pre','orig near','A pre','A near','B pre','B near']).to_string())
# expansion point sensitivity
qpre = Otr[...,s_q][pre]; q0b = qpre.mean(0); q0b/=np.linalg.norm(q0b)
J_b = 2*np.einsum('kij,j->ki', M, q0b); c0_b = fq(q0b)
Wd = {k: v.copy() for k,v in W_orig.items()}
Dm = 1/sd[s_m]
Wd['b0'] = W_orig['b0'] - W_orig['W0'][:,s_p]@(bvec/sd[s_p]) - W_orig['W0'][:,s_m]@(Dm*(c0_b + J_b@(mu[s_q]-q0b)))
Wd['W0'][:,s_q] += -(W_orig['W0'][:,s_m]*Dm)@J_b*sd[s_q][None,:]
print('B with q0 = mean pre-grasp orientation', q0b.round(3), 'resid', resid(Wd, Opert), 'diff of actions to B', np.abs(act(Wd,Opert)-act(WB,Opert)).mean().round(4))
# per-episode residual for B under bias
dB = np.abs(act(WB, Opert)-A0)[...,:7].mean(-1)
per_ep = np.array([dB[e][pre[e]].mean() if pre[e].any() else np.nan for e in range(100)])
print('per-episode pre-grasp residual B: median', np.nanmedian(per_ep).round(4), '90%', np.nanpercentile(per_ep,90).round(4), 'max', np.nanmax(per_ep).round(4))
```