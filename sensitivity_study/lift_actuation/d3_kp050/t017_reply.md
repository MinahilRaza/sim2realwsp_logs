HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that makes the gripper close prematurely above the cube and knock it.

Variant B (lateral rows ×0.3, wrist-pitch j5 ×0.5, j1/j3 and gripper untouched) is as stable as A: ρ median 0.918, p95 0.958, none of the sampled states above 1. It also stays stable in about 95% of states at a 5-step delay or with kp back at the training value. Unlike A it leaves the calm descent drive (j1 1.0, j3 0.99) exactly as trained. Lateral-only C leaves less margin, with 15% of states above 1 at k=5 and 27% at full kp, so I choose B. I will save B as a row-wise edit of W2 and b2, verify it through the official load path on all recorded observations, and keep a copy. The offline check is that the gripper output and the j1/j3 outputs are bit-identical, that the other rows scale exactly, and that the action sign is preserved in 100% of states.

```python
SB=vec(0.30,1.0,1.0,0.50)
W2n=load_original('W2').copy(); b2n=load_original('b2').copy()
for j in range(7): W2n[j]*=SB[j]; b2n[j]*=SB[j]
save_edit('W2',W2n); save_edit('b2',b2n); print('edited',edited())
Wc=current_weights()
for nm,D in [('train',tr),('target',tg)]:
    a0=act(W_o,D['obs']);a1=act(Wc,D['obs']); r0=out_raw(W_o,D['obs'].reshape(-1,60).astype(float)); r1=out_raw(Wc,D['obs'].reshape(-1,60).astype(float))
    print(nm,'max |raw1 - S*raw0|',np.abs(r1-np.r_[SB,1.]*r0).max(),'gripper/j1/j3 diff',np.abs((r1-r0)[:,[1,3,7]]).max(),'sign agree',(np.sign(a0)==np.sign(a1)).mean())
    for lab,sl in [('20-70',slice(20,70)),('70-130',slice(70,130)),('130-500',slice(130,500))]: print('  ',lab,'rms arm edit',np.sqrt((a1[:,sl,:7]**2).mean((0,1))))
import shutil,os; os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy('/work/edited/'+f,'/work/best_1/'+f)
open('/work/notes.md','a').write("""- SUBMITTED edit B (run 16): W2,b2 rows: j0,2,4,6 x0.30, j5 x0.50, j1,j3,gripper unchanged. Target-model rho med .918 p95 .958 (orig 1.07/1.16); robust to k=5 and kp 0.35-1.0. Alternatives: predictor-only rho 1.2 (bad), lat-only, sag .75 (bends descent). Copies in /work/best_1.
""")
```