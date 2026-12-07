HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback loop mostly through joints 0, 2, 4 and 6. The resulting 7-14-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The localisation survives removal of my mask, in slightly weaker form. With saturated gains kept, joints 0, 2, 4, 6 carry 82/85/81% of the unstable modes and joints 1+3 carry 8-9% (not ~0%). On unsaturated grasp states it is 87% vs 8%. The edited loop is also stable without the mask (p90 1.003/0.992/0.990 vs 1.139/1.265/1.197). The recorded spectra agree independently: training oscillates at a period of 2 steps, and the target at 7.4-14 steps (8.3-12.5 in approach with a coarse 50-step window). Approach rms in joints 0, 2, 4, 6 rises 3-9 fold while joints 1 and 3 do not grow. So I save the edit: W2 and b2 rows 0, 2, 4, 6 × 0.4 and row 5 × 0.5, joints 1 and 3 unchanged, and b2[7] + 0.065, the value derived from delay × descent speed × slope and not from the table. The offline check, stated beforehand, is that the arm rows change exactly as specified, gripper actions change only by the bias, and the saved tensors reload identically.

```python
import shutil
g_=np.array([.4,1,.4,1,.4,.5,.4]); W2n=load_original('W2').copy(); b2n=load_original('b2').copy()
W2n[:7]*=g_[:,None].astype(W2n.dtype); b2n[:7]*=g_.astype(b2n.dtype); b2n[7]+=.065
save_edit('W2',W2n); save_edit('b2',b2n)
Wf=current_weights(); print('edited',edited(),{k:(np.abs(Wf[k]-Wo[k]).max()) for k in SHAPES})
for nm,Ob in [('train',tr['obs']),('target',ta['obs'])]:
    X=Ob.reshape(-1,60); r0=policy_forward(Wo,X)[5]; r1=policy_forward(Wf,X)[5]
    print(nm,'max dev from spec: arm',np.abs(r1[:,:7]-r0[:,:7]*g_).max(),'gripper',np.abs(r1[:,7]-r0[:,7]-.065).max(),'| grip sign flips %.4f'%((r0[:,7]>0)!=(r1[:,7]>0)).mean())
for ph,(a,b) in {'approach 0-60':(0,60),'grasp 60-120':(60,120),'hold/later 120-500':(120,500)}.items():
    for nm,Ob in [('train',tr['obs']),('target',ta['obs'])]:
        X=Ob[:,a:b].reshape(-1,60); print('  %-20s %-6s mean|da| per action'%(ph,nm),np.abs(policy_act(Wf,X)-policy_act(Wo,X)).mean(0))
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_1/')
open('/work/notes.md','w').write('''DIAGNOSIS: pure 2-step action delay (arm+gripper; R2 peak d=2 in target, d=0 in train), kp ~37.5 vs 50 (acc fit 38 vs 51). No payload/slip change, obs at t0 identical.
Loop unstable (period ~9 model; 7.4-14 recorded; train period 2). Unstable modes 81-87% in joints 0,2,4,6; j1+j3 8-9% (first version had ~0 due to masking saturated rows; corrected in run 20).
EDIT (saved, best_1): W2/b2 rows 0,2,4,6 x0.4; row 5 x0.5; rows 1,3 x1; b2[7]+=0.065 (delay*descent 1.7mm/step*slope 0.019/mm).
Refuted: lead on joint_vel columns, acc/vel column removal (do not stabilise), uniform arm scaling and path-preserving p variants (hover before closing), vel x 1/s.
Variants compared (hand-written lists, no keep-best loop): 48 distinct edits in runs 8,9,12,17,19 + original. Run 11, 15 crashed (own bugs).
Cannot measure success: no simulator.
''')
print(os.listdir('/work/edited'),os.listdir('/work/best_1'))
```