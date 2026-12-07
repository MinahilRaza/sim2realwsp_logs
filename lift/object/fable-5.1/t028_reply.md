HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis (set point +0.8 cm plus a slowly-corrected residual, sd 0.65 cm) that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

Removing the set point alone would barely help: the collision fraction for a 2.45 cm cube drops only from 30% to 22% at best, because the residual tracking error (sd 0.65 cm, corrected at only ~1.5%/step) dominates the ≤0.54 cm tolerance at high relative yaw — so a pure bias is not worth its side effects. A gain increase on the gripper_to_cube y input would act on both terms (set point shrinks by 1/s in true units, residual decays faster), and its hover side effects were mild (hover g2c y≈0). I will estimate the collision fraction under gain scalings 1.5/2/3 with a simple decay model of the residual, and inspect where the approach action changes concentrate (they should be in joints 1 and 3, the eef-y movers, with vertical and gripper commands unchanged) and whether early-phase commands saturate; if the edit mostly re-weights the lateral y pathway and cuts predicted collisions substantially, it is a candidate complement, otherwise I drop it.

```python
rng = np.random.default_rng(0)
rel = np.radians(rng.uniform(0,45,20000)); ext_s = 0.0245*(np.cos(rel)+np.sin(rel))
g0 = 0.015; N=40
for s in [1.0,1.5,2.0,3.0]:
    decay = np.exp(-g0*s*N)/np.exp(-g0*N)      # residual relative to baseline
    offs = rng.normal(-0.0054/s, 0.0065*decay, 20000)    # systematic part scales 1/s (set point), residual shrinks
    print('gain x%.1f: predicted collision fraction (2.45cm cube) %.2f ; mean|off| %.4f' % (s, (np.abs(offs)+ext_s>0.04).mean(), np.abs(offs).mean()))
# where do the action changes concentrate for scaling 2x?
Wd = scale_y(W, 2.0)
for n in ['early (t<20)','train approach','onset','target hover']:
    O = sets2[n]; A1 = base2[n]; A2 = act_w(Wd,O); d = A2-A1
    print('%-15s mean|da| per output:' % n, np.abs(d).mean(0).round(3), ' sat frac a0,a2: %.2f %.2f -> %.2f %.2f' % ((np.abs(A1[:,0])>0.99).mean(), (np.abs(A1[:,2])>0.99).mean(), (np.abs(A2[:,0])>0.99).mean(), (np.abs(A2[:,2])>0.99).mean()))
# is the y correction direction right? on descent states, correlation between g2c y and vy command before/after
v1 = vxy(act(seg_o)); v2 = vxy(act_w(Wd, seg_o)); gy = seg_o[:,8]
print('corr(g2c y, vy): orig %.2f -> scaled %.2f ; slope orig %.4f -> %.4f' % (np.corrcoef(gy,v1[:,1])[0,1], np.corrcoef(gy,v2[:,1])[0,1], np.polyfit(gy,v1[:,1],1)[0], np.polyfit(gy,v2[:,1],1)[0]))
```