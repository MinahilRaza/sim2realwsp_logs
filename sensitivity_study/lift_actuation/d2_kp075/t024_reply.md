HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback loop mostly through joints 0, 2, 4 and 6. The 7-14-step limit cycle makes the policy close too high on the cube or open for several steps at a time, so episodes miss, drop the cube, or hold it with too little height margin.

Grasp height decides success margin. The eef rests at ~63 mm in both environments, so cube height ≈ 63 + 0.6-0.9 × (grip2cube z). Training grasps at -0.4 mm on average (first closure median -2.1), target at -9.8 mm (median -12.2), and grasps in the -20 to -12 band rest at 44.9 mm on average with a minimum of 38.9, below the 40 mm limit. That makes my +0.065 gripper bias the wrong direction of risk: it closes earlier, i.e. about 3.4 mm higher. It costs ~2-3 mm of hold height, while the hold benefit it bought was small (negative command in 3.3% → 1.9% of smooth hold states). A closing bias is also not needed for timing, because the delay hits the gripper and arm equally, so the close/lift order is preserved. I therefore remove it (b2[7] back to the original). The final edit is the row scaling alone, which is a smaller edit that touches only what the loop analysis implicates. I verify it, keep the previous version as best_1 and the new one as best_2, and update the notes.

```python
g_=np.array([.4,1,.4,1,.4,.5,.4]); W2n=load_original('W2').copy(); b2n=load_original('b2').copy()
W2n[:7]*=g_[:,None].astype(W2n.dtype); b2n[:7]*=g_.astype(b2n.dtype)
save_edit('W2',W2n); save_edit('b2',b2n)
Wf=current_weights(); print('edited',edited())
X=ta['obs'].reshape(-1,60); r0=policy_forward(Wo,X)[5]; r1=policy_forward(Wf,X)[5]
print('arm rows dev from spec',np.abs(r1[:,:7]-r0[:,:7]*g_).max(),' gripper row identical:',np.abs(r1[:,7]-r0[:,7]).max()==0,' rows 1,3 identical:',np.abs(r1[:,[1,3]]-r0[:,[1,3]]).max()==0)
print('final edit vs Wc1 (analysed as lat.4 j5 .5):',{k:float(np.abs(Wf[k]-Wc1[k]).max()) for k in ('W2','b2')})
print('rho with mask removed, target loop d=2 kp37.5:',{nm:tuple(np.round(np.percentile([mode_part2(Wf,o,h)[2] for o in S_],[50,90]),3)) for nm,S_,h in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]})
print('rho with mask removed, training loop d=0 kp50 :',{nm:tuple(np.round(np.percentile([scan(Wf,[o],h,50,0)[0] for o in S_],[50,90]),3)) for nm,S_,h in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]})
print('gripper hold, final (train s=.2, target s=.2):',holds(Wf,tr['obs'],.2),holds(Wf,ta['obs'],.2)); print(table(Wf,.87))
os.makedirs('/work/best_2',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_2/')
with open('/work/notes.md','a') as f: f.write('''
UPDATE (run 23/24): hold eef height ~63 mm in both envs, cube height = 63 + 0.6..0.9*g2c_z; target grasps ~10 mm too high. Seeds 23 and 44 fail by height, not by drop.
FINAL EDIT: W2/b2 rows 0,2,4,6 x0.4, row 5 x0.5, gripper untouched (bias +0.065 removed: it closes 3.4 mm higher = wrong risk direction). Saved best_2 = /work/edited; best_1 = with bias.
Disclosure: 48 distinct weight edits were printed/compared in hand-written lists.
''')
```