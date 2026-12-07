HYPOTHESIS: The target adds a constant bias b = (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm) to cube_pos and gripper_to_cube_pos. The bias is the main failure cause, mis-centring grasps by about 1 cm in x.

Fix A (subtracting the x-bias inside b0) passed all three offline checks:
- No clipping on these channels anywhere: max |x| = 3.5–4.0 against a clip of 10. Only channels 58–59 (gripper velocity) ever clip, and only in training.
- On synthetically corrupted training observations, the systematic action shift disappears. Mean action deviations drop from up to +0.095 to ≤ 0.005, leaving only the zero-mean noise jitter (0.052 / 0.067 / 0.068 by phase).
- On recorded target observations, the edited policy equals the original policy run on bias-removed observations to 3e-8.

I'll save Fix A as the current candidate and back it up. Then I'll run a closed-loop-relevant check on the real target data. At the recorded target states where the gripper was off-centre (true g2c_x < −1.5 cm) during the grasp phase, Fix A should command eef motion toward −x, i.e. toward the true cube centre. I'll get eef motion from a data-fitted local Jacobian, a model of the data and not a simulator. If the commanded x-motion shifts toward −x compared with the original policy's actions there, the edit corrects the mis-aim in the situations that actually caused the failures.

```python
import shutil
save_edit('b0', W_A['b0'])
print(edited())
if os.path.exists('/work/best_A'): shutil.rmtree('/work/best_A')
shutil.copytree('/work/edited','/work/best_A')
with open('/work/notes.md','a') as f:
    f.write("""
- Refined bias (target-train obs, cube at rest steps 5-70): b=(0.0100,-0.0001,0.0000) SE 0.0001; constant across episodes (between-ep std 0.0004 = noise expectation).
- ep11 target: closed with eef 1.8cm off-centre (train 1.2), cube pushed to 3.5cm offset, missed (gq 0.001), regrasp 80 steps later.
- Gripper 'sign-integrator' memory assumption REJECTED by data (integrator state inconsistent with closed fingers).
## Fix A (saved, /work/best_A): b0 -= W0[:,0]*0.0100/sd0 + W0[:,7]*0.0100/sd7 (input-pathway bias removal, x only)
- checks: no clipping (|x|<4 on ch 0,7); synthetic corrupted train obs -> systematic action shift removed (mean da <=0.005), only noise jitter remains (0.05-0.07);
  on target obs edited == orig(obs-b) to 3e-8.
""")
# local Jacobian dEEF/dq from data near grasp poses (model of the data)
o=tr['obs']; m = (phase==1)|(phase==0)&(np.linalg.norm(o[:,:,g2c],axis=2)<0.06)
dq = (o[:,1:,jp]-o[:,:-1,jp])[m[:,:-1]]; de = (o[:,1:,eef]-o[:,:-1,eef])[m[:,:-1]]
J = np.linalg.lstsq(dq, de, rcond=None)[0].T   # 3x7
print('J fit R2 per axis', [round(1-((de[:,k]-dq@J[k])**2).sum()/((de[:,k]-de[:,k].mean())**2).sum(),3) for k in range(3)])
def eef_cmd(a): return (0.05*a[...,:7])@J.T  # commanded eef displacement (m) per step
A_tg_A = act(W_A, o_tg)
# situations: target grasp-phase-like steps (before first lift), close to cube, off-centre in x
true_g2c = o_tg[:,:,g2c]-BIAS
fl_tg=[np.argmax(tg['is_success'][e]) if tg['is_success'][e].any() else 500 for e in range(20)]
before = np.arange(500)[None,:] < np.array(fl_tg)[:,None]
near = np.linalg.norm(true_g2c,axis=2)<0.04
for lab,sel in [('true g2c_x < -0.015', before&near&(true_g2c[:,:,0]<-0.015)), ('|true g2c_x|<0.005', before&near&(np.abs(true_g2c[:,:,0])<0.005)), ('true g2c_x > 0.01', before&near&(true_g2c[:,:,0]>0.01))]:
    c0=eef_cmd(A_tg[sel]); c1=eef_cmd(A_tg_A[sel])
    print(f'{lab:22s} n={sel.sum():4d} cmd eef dx orig {c0[:,0].mean()*1000:+.2f}mm  fixA {c1[:,0].mean()*1000:+.2f}mm | a7 orig {A_tg[sel][:,7].mean():.2f} fixA {A_tg_A[sel][:,7].mean():.2f}')
```