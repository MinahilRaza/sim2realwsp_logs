HYPOTHESIS: The 2-step action delay plus the 1.2-1.4x stronger arm response turn the policy's high-gain arm feedback into a limit cycle of about 7 steps. Compensating the dead time with late-phase constants, without passing joint 1's clipped excess into the other joints, stabilises nearly all recorded states at the measured plant.

Variant B meets the acceptance rule I set before the run. Joint-3 reach error falls from 0.26 (A) and 0.23 (saved) to 0.14, mean a3 is 0.70 against an intended 0.69, and hold states above 1 are 4% (train) and 2% (target). The overall t+2 reach error is 0.116, the lowest of the stable edits and below the original's 0.137. I therefore accept B.

The cost is small: at gain 1.2 B has 30% of hold states above 1 against 27% for A, and at delay 3 it is 56% against 53%. Neither holds at a 3-step delay, so the edit tolerates a shorter delay or weaker arm but not a longer delay or much stronger arm.

Two labels in my last message were wrong. The 11-step residual mode was measured on the saved averaged edit and not on the late-phase one, and the ablations were of the averaged edit. The tally is now 19 weight sets scored offline.

The states in TS were the ones I used to select A and B, so their fractions are optimistic. Before ending I save B, verify the saved tensors, and recompute stability on fresh random states (new seed, four phases, all 100 and 20 episodes), together with the plant variations and the gripper onset. The fresh hold fraction should stay below about 6%. If it is much higher, I'll report it and reconsider.

```python
for k in ('W0','b0','W2','b2'): save_edit(k, B[k].astype(W[k].dtype))
shutil.rmtree('/work/best_2',ignore_errors=True); shutil.copytree('/work/edited','/work/best_2')
fin={k:np.asarray(current_weights()[k],float) for k in NAMES}
print('saved:',edited(),'max diff to B (float32 rounding):',max(np.abs(fin[k]-B[k]).max() for k in NAMES),'W1,b1 untouched:',np.array_equal(fin['W1'],W['W1']) and np.array_equal(fin['b1'],W['b1']))
print('W2 rows 0-6 not a constant multiple of original: ratio spread',np.round([ (fin['W2'][i]/W['W2'][i])[np.abs(W['W2'][i])>1e-3].std() for i in range(7)],3),'| row 7 unchanged:',np.array_equal(fin['W2'][7],W['W2'][7]))
TS=({(nm,p):phase_states(o,160,*PH[p],seed=101+j) for j,p in enumerate(PH) for nm,o in (('train',tro),('target',tgo))})
print('FRESH states (seed 101+, not used for choosing):'); allphase('original',Wsave); allphase('final B',fin)
grid('final B',fin)
# edited vs original action difference by phase, all episodes
for nm,o in (('train',tro),('target',tgo)):
    d=np.clip(policy_forward(fin,o.reshape(-1,60))[5].reshape(o.shape[0],500,8),-1,1)-np.clip(policy_forward(Wsave,o.reshape(-1,60))[5].reshape(o.shape[0],500,8),-1,1)
    print(nm,'mean |action change| joints reach/grasp/lift/hold',[round(float(np.abs(d[:,a:b,:7]).mean()),3) for a,b in ((0,70),(70,110),(110,160),(160,480))],'gripper',[round(float(np.abs(d[:,a:b,7]).mean()),3) for a,b in ((0,70),(70,110),(110,160),(160,480))])
on=onset(tgo,np.clip(policy_forward(fin,tgo.reshape(-1,60))[5].reshape(20,500,8)[...,7],-1,1),2); print('target, +2-step onset of the final edit: mean',np.nanmean(on,0).round(4),'(train orig',np.nanmean(on_tr,0).round(4),')')
open('/work/notes.md','a').write('\n- Run 17/18: B (late S, late D, column-1 off-diagonals of S zero) saved and is the submitted candidate; copy in /work/best_2. j3 reach err 0.14 (A 0.26), reach t+2 err 0.116. Hold train frac>1 ~4%. Not stable at delay 3 (about half of hold states >1), gain 1.2 about 30%. 19 weight sets scored offline; B was the only one meeting the pre-set rule.\n')
```