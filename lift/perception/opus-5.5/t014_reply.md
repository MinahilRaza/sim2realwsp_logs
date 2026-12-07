HYPOTHESIS: The target adds a constant bias b = (+0.0100, −0.0001, 0.0000) m (SE 0.0001) plus white Gaussian noise (σ ≈ 3 mm) to cube_pos and therefore to gripper_to_cube_pos. The x-bias is the main cause of failure: the policy places the gripper about 1 cm too far in +x and closes off-centre. The cube is then pushed away (ep 11: fully closed on nothing, gq 0.001) or grasped by its edge (eps 0, 10, 18), and later dropped.

Two results support this:
- **The bias is a fixed sensor offset.** The per-episode bias estimates (0.0092–0.0107) vary only as much as the noise predicts (between-episode std 0.0004 vs 0.00037 expected), so the bias is constant, not drawn per episode.
- **Ep 11 failed through the bias.** It started closing with the gripper 1.8 cm off-centre, versus 1.2 cm in the matched training run at the same moment. The cube was shoved to a 3.5 cm offset, the grasp missed, and the regrasp only came 80 steps later.

Fix A addresses the cause in the input pathway. I fold the subtraction of the x-bias into b0: b0 ← b0 − W0[:,cube_x]·(0.0100/σ_cube_x) − W0[:,g2c_x]·(0.0100/σ_g2c_x). The first layer then computes exactly what it would compute on the true position, as long as the normalised inputs are not clipped. The y and z estimates are within 1 SE of zero, so I leave them alone. Before saving I will check three things:
1. Clipping never occurs on these channels in the recorded data.
2. On the synthetically corrupted training observations, the edited policy's actions differ from the clean actions only by the noise-only deviation (approach 0.052, grasp 0.067, lift 0.068), i.e. the systematic part (mean shift +0.095 on joint 4) disappears.
3. On the recorded target observations, the edited policy equals the original policy run on bias-removed observations.

```python
mu = NORM['obs_mean']; sd = np.sqrt(NORM['obs_var']+NORM['epsilon']); clipv=NORM['clip_obs']
BIAS = np.array([0.0100, 0.0, 0.0])
def bias_corrected_b0(W, bias=BIAS):
    b0 = W['b0'].copy()
    for k in range(3):
        if bias[k]!=0:
            b0 = b0 - W['W0'][:, cp.start+k]*bias[k]/sd[cp.start+k] - W['W0'][:, g2c.start+k]*bias[k]/sd[g2c.start+k]
    return b0
W_A = dict(W_orig); W_A['b0'] = bias_corrected_b0(W_orig)
# 1) clipping check on channels cube x / g2c x across all data
for name,o in [('train',tr['obs']),('target',tg['obs'])]:
    xx = (o.reshape(-1,60)-mu)/sd
    print(name,'max |x| cube_x %.2f g2c_x %.2f'%(np.abs(xx[:,0]).max(), np.abs(xx[:,7]).max()), ' any clip in all channels:', (np.abs(xx)>clipv).mean(0).nonzero()[0])
# 2) synthetic corrupted training obs
A_A_bn = act(W_A, O_bn); report(A_A_bn, 'Fix A on bias+noise corrupted train obs')
A_A_b = act(W_A, O_b); print('Fix A on bias-only corrupted: max |a - clean| =', np.abs(A_A_b-A_clean).max())
# 3) target obs: edited policy == original on bias-removed obs
Otg_fixed = o_tg.copy(); Otg_fixed[:,:,cp]-=BIAS; Otg_fixed[:,:,g2c]-=BIAS
print('target: max |A_edit(obs) - A_orig(obs-b)| =', np.abs(act(W_A,o_tg)-act(W_orig,Otg_fixed)).max())
```