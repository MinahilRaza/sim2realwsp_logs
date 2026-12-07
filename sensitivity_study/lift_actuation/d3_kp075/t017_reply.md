HYPOTHESIS: The 3-step action delay (and kp 37.5) makes the lateral joint loops of the learned policy oscillate slowly, which flips a7 into long "open" runs that drop the cube; scaling down the lateral W2 rows (with a mild in-plane scale) removes the excess loop gain, which is the cause.

The pre-save checks behave as predicted, with the caveats noted. The gripper row is untouched (a7 difference 0.0 and sign agreement 1.000 everywhere, which is trivially true because I do not change row 7). The lateral commands shrink from 0.49–0.68 rms to 0.13–0.23 rms. On the fraction of steps where the original is saturated the lateral direction changes slightly (cosine 0.985 on train, 0.958 on target, not 1). In-plane clipped actions change by 0.064–0.066 on average (|a0| mean 0.43–0.47), mainly on unsaturated states. The slowest lateral mode at g=0.25 (gain 0.046 per step) has a settling time (e^-3) of 66 steps, but its loading on eef y is 0.093, against 0.594 for the strong mode that settles in 19 steps, so y alignment before grasp should not be slowed much. I now save W2 and b2 with rows 0,2,4,6 scaled by 0.25 and rows 1,3,5 by 0.8, and verify from disk that only those rows changed, that the forward pass through the saved weights equals the predicted outputs on all recorded observations, and that a7 is unchanged. Honest limits that I will put in the notes: the (g_lat, g_inp) pair was chosen by me from the linear loop model after looking at several settings (about 16 pairs in total over runs 6, 7, 9, 14 and 15), so it is a margin-based choice, not an independent measurement; and I have no simulator, so the success rate is a prediction.

```python
W2o=np.asarray(load_original('W2')).copy(); b2o=np.asarray(load_original('b2')).copy(); print('dtypes',W2o.dtype,b2o.dtype,W2o.shape,b2o.shape)
g=np.ones(8,dtype=float); g[LAT]=0.25; g[INP]=0.8; print('row scales',g)
W2new=(W2o.astype(float)*g[:,None]).astype(W2o.dtype); b2new=(b2o.astype(float)*g).astype(b2o.dtype)
save_edit('W2',W2new); save_edit('b2',b2new)
print('edited:',edited())
# verification from disk
Wc=current_weights()
for k_ in ['W0','b0','W1','b1']:
    print(k_,'unchanged:',np.array_equal(np.asarray(Wc[k_]),np.asarray(W[k_])))
dW=np.asarray(Wc['W2'],float)-np.asarray(W2o,float); db=np.asarray(Wc['b2'],float)-np.asarray(b2o,float)
print('W2 rows changed (max abs row diff):',np.abs(dW).max(1).round(4),' b2 diff',db.round(4))
print('ratio W2new/W2orig per row (median):',[float(np.median(np.asarray(Wc['W2'],float)[i]/W2o[i].astype(float))) for i in range(8)])
for nm,o in [('train all',OTa.reshape(-1,60)),('target',OGa.reshape(-1,60))]:
    oC=np.asarray(policy_forward(Wc,o)[-1],float); oE=edited_outs(o,0.25,0.8)
    print(nm,'saved-forward equals predicted: max diff %.1e ; a7 diff %.1e'%(np.abs(oC-oE).max(),np.abs(oC[:,7]-np.asarray(policy_forward(W,o)[-1],float)[:,7]).max()))
import shutil; shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True); print(os.listdir('/work/best_1'))
open('/work/notes.md','a').write('''
## Current best edit (saved, /work/edited, copy in /work/best_1)
W2, b2 rows 0,2,4,6 (lateral joints) x0.25 and rows 1,3,5 (in-plane) x0.8; all else original. a7 row untouched.
Why: delay 3 + kp 37.5 makes lateral loop rho90 1.17-1.22; scaled pair (0.25,0.8) keeps rho90 <=1.000 at reach/near/grasped (target plant), 1.000/1.000/0.985 in train plant, 1.0 at delay 4; drop mechanism: 15/18 target drops are preceded by a7<0 runs of >=5 (train 0/13), caused by the slow oscillation.
Rejected: in-plane lead at full gain (rho90 up to 1.107); acc-input scaling (long open runs 44->52); x lag at t=20 does not separate success from failure.
Open: in-plane contribution, vel-input scaling (runs 44->20) not included; success in target not measurable offline. Settings were picked by me from tables (not an automatic search).
''')
```