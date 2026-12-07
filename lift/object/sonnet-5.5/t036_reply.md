HYPOTHESIS: the early closing after a fingertip collision comes from the velocity-based "arrived" detector, and amplifying the g2c z reading does not touch it (the stall a_grip stays at +0.41-0.44). The y-amplification fix has a side effect on a_grip, but part of that side effect could be avoided by amplifying the y reading only in the layer-0 units that carry the lateral command and not the gripper command.

The g2c z amplification does nothing for the stall states (+0.449 to +0.408), so I'm dropping it. For the y reading I'll measure each layer-0 unit's causal influence with single-unit counterfactual forward passes (adding a small offset to one unit's pre-activation and recording the change in commanded lateral motion and in a_grip, averaged over the recorded descent states). The aim is to see whether a clean subset of units carries the lateral correction with little a_grip influence. If the ratio is poor, I'll drop lateral amplification entirely and finish with the payload-compensation fix and the cube-height calibration.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def fwd_from_h0(Wd, h0):
    pre1 = h0@Wd['W1'].T + Wd['b1']; h1=np.tanh(pre1); return np.clip(h1@Wd['W2'].T + Wd['b2'], -1, 1)
Sd = Dd_tg[::2]                      # target descent states
Jd = np.array([jac(q) for q in Sd[:,10:17]])
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Wo, Sd)
base_out = fwd_from_h0(Wo, h0_)
def eff(out):  # (cmd_y mm/step, a_grip)
    cy = np.einsum('nj,nj->n', Jd[:,1,:], 0.05*out[:,:7])*1000
    return cy, out[:,7]
cy0, ag0 = eff(base_out)
eps = 0.2
lam = np.zeros(256); gam = np.zeros(256); lam_z=np.zeros(256)
for i in range(256):
    h = h0_.copy(); h[:,i] = np.tanh(pre0_[:,i]+eps)
    o2 = fwd_from_h0(Wo, h); cy, ag = eff(o2)
    lam[i] = (cy-cy0).mean()/eps; gam[i] = (ag-ag0).mean()/eps
    lam_z[i] = (np.einsum('nj,nj->n', Jd[:,2,:], 0.05*(o2[:,:7]-base_out[:,:7]))*1000).mean()/eps
w8 = Wo['W0'][:,8]
# effect of scaling y weight of unit i by m: dpre_i = (m-1)*w8_i*x8 (x8 normalized y reading, mean over states)
x8 = x_[:,8].mean()
contrib_y = lam*w8*x8; contrib_g = gam*w8*x8; contrib_z = lam_z*w8*x8
print('x8 mean %.3f ; total sum over all units for m-1=1: d cmd_y %.2f mm/step, d a_grip %.3f, d cmd_z %.2f'%(x8, contrib_y.sum(), contrib_g.sum(), contrib_z.sum()))
order = np.argsort(-np.abs(contrib_y))
print('top 12 units by |lateral contribution|: unit, w8, contrib_y, contrib_grip, contrib_z')
for i in order[:12]: print(i, '%.3f %.3f %.4f %.3f'%(w8[i], contrib_y[i], contrib_g[i], contrib_z[i]))
# rule: keep units with lateral contribution of the corrective sign, and |grip contrib| < 0.15*|lateral contrib|
sign = np.sign(contrib_y.sum())
for ratio in [0.05,0.1,0.2,0.3,0.5]:
    sel = (np.sign(contrib_y)==sign) & (np.abs(contrib_g) < ratio*np.abs(contrib_y)) & (np.abs(contrib_y)>0.02)
    print('ratio<%.2f: n units %d, sum d cmd_y %.2f, sum d a_grip %.3f, sum d cmd_z %.2f'%(ratio, sel.sum(), contrib_y[sel].sum(), contrib_g[sel].sum(), contrib_z[sel].sum()))
```