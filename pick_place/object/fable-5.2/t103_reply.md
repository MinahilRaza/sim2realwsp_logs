HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The chosen interlock passes the last model checks. On the 20 recorded target approaches there are no aborts and no shallow closures: all ten failures move to closing at 2.2–3.8 cm, and all ten successes stay in the good or palm-first class. With the carton 8 mm shorter or taller the result holds (0% shallow, 1–2% aborts, 80–90% good), so the size-aware depth reading does its job. On the tall training carton it gives 60% good, 39% palm first and 1% aborts, so training success may dip somewhat; that is the reported, not the required, number.

I considered a shallower release to cut the palm-first share but am keeping d0 = 0.014: narrow fingers at shallow depth failed 10 of 10 in the target, whereas deep approaches with wide fingers succeeded in 11 of 12 recorded cases, and the model's depth error is about 0.5 cm.

I now save this interlock, replacing C3, in a self-contained block that recomputes the normalisation constants and unit mean activations from the data, builds the six tensors, saves them, verifies the saved weights against the float64 construction on all recorded observations, and copies them to /work/best_3. I also append the findings of runs 81–102 to the notes.

```python
import numpy as np, os, shutil
# ---------- self-contained construction of the submitted edit (two-condition closing interlock, "D2") ----------
_tr=np.load('/data/train_rollouts.npz',allow_pickle=True); _tg=np.load('/data/target_rollouts.npz',allow_pickle=True)
_ALL=np.concatenate([_tr['obs'].reshape(-1,64),_tg['obs'].reshape(-1,64)]).astype(np.float64)
_mean=np.asarray(NORM['obs_mean'],dtype=np.float64); _std=np.sqrt(np.asarray(NORM['obs_var'],dtype=np.float64)+float(NORM['epsilon']))
_W={n:load_original(n).astype(np.float64).copy() for n in NAMES}
_fw=policy_forward(_W,_ALL); _m0=np.asarray(_fw[2]).mean(0); _m1=np.asarray(_fw[4]).mean(0)      # mean activity of every hidden unit, original weights
U_DEPTH,U_GAP,U_GATE=229,75,190            # reused units (h0, h0, h1): among the least important by mean ablation
ZF,TR_=0.8,52.0/27.0                         # bin floor height; (carton top height above floor)/(carton origin height above floor)
D0,F_SAFE,KAP,KAP_F,A_,C_=0.014,0.035,250.0,500.0,3.0,10.0
E={n:_W[n].copy() for n in NAMES}
# 1) fold the mean activity of the reused units into the next layer's biases (mean ablation of their old role)
E['b1']=E['b1']+_W['W1'][:,U_DEPTH]*_m0[U_DEPTH]+_W['W1'][:,U_GAP]*_m0[U_GAP]
E['b2']=E['b2']+_W['W2'][:,U_GATE]*_m1[U_GATE]
# 2) h0[229] = tanh(250*(eef_z - top_z + 0.014)), top_z = 0.8 + (52/27)*(milk_z - 0.8)   (+1: grip site shallower than ~1.4 cm below the carton top)
E['W0'][U_DEPTH,:]=0.0; E['W0'][U_DEPTH,51]=KAP*_std[51]; E['W0'][U_DEPTH,9]=-KAP*TR_*_std[9]
E['b0'][U_DEPTH]=KAP*(_mean[51]-TR_*_mean[9]-ZF*(1-TR_)+D0)
# 3) h0[75] = tanh(500*(0.035 - f)), f = finger half-gap = 0.5*(gripper_qpos[0]-gripper_qpos[1])   (+1: fingers already narrower than 35 mm)
E['W0'][U_GAP,:]=0.0; E['W0'][U_GAP,60]=-0.5*KAP_F*_std[60]; E['W0'][U_GAP,61]=0.5*KAP_F*_std[61]
E['b0'][U_GAP]=KAP_F*(F_SAFE-0.5*(_mean[60]-_mean[61]))
# 4) h1[190] = tanh(3*(h0[229]+h0[75]-1))   (~+1 only when BOTH hold, ~-1 otherwise); the two h0 units feed nothing else
E['W1'][:,U_DEPTH]=0.0; E['W1'][:,U_GAP]=0.0; E['W1'][U_GATE,:]=0.0
E['W1'][U_GATE,U_DEPTH]=A_; E['W1'][U_GATE,U_GAP]=A_; E['b1'][U_GATE]=-A_
# 5) gripper output += -(10/2)*(1+h1[190]): 0 when the interlock is off, about -10 (open) when on; unit 190 drives nothing else
E['W2'][:,U_GATE]=0.0; E['W2'][7,U_GATE]=-0.5*C_; E['b2'][7]=E['b2'][7]-0.5*C_
for n in NAMES:
    o_=load_original(n)
    if n in ('W0','b0','W1','b1','W2','b2'): save_edit(n,E[n].astype(o_.dtype))
print('edited tensors:',edited())
# ---------- verification of what is on disk ----------
Wsv=current_weights(); out_sv=np.asarray(policy_forward(Wsv,_ALL)[5],dtype=np.float64); out_64=np.asarray(policy_forward(E,_ALL)[5],dtype=np.float64); out_or=np.asarray(_fw[5],dtype=np.float64)
print('saved vs float64 construction: max |d out| %.2e | saved vs in-kernel WD2: max |d out| %.2e'%(np.abs(out_sv-out_64).max(),np.abs(out_sv-np.asarray(policy_forward(WD2,_ALL)[5])).max()))
for n in ('W0','b0','W1','b1','W2','b2'):
    o_=load_original(n).astype(np.float64); e_=np.asarray(load(n),dtype=np.float64); print('  %s: shape %s dtype %s | entries changed %d | finite %s'%(n,e_.shape,load(n).dtype,int((np.abs(e_-o_)>0).sum()),bool(np.isfinite(e_).all())))
h0s=np.asarray(policy_forward(Wsv,_ALL)[2]); h1s=np.asarray(policy_forward(Wsv,_ALL)[4])
dep_all=(ZF+TR_*(_ALL[:,9]-ZF)-_ALL[:,51]); f_all=0.5*(_ALL[:,60]-_ALL[:,61])
gate=0.5*C_*(1+h1s[:,U_GATE])
print('gate arithmetic on all recorded observations: max |h0[229]-tanh(250(d0-depth))| %.1e | max |h0[75]-tanh(500(fs-f))| %.1e'%(np.abs(h0s[:,U_DEPTH]-np.tanh(KAP*(D0-dep_all))).max(),np.abs(h0s[:,U_GAP]-np.tanh(KAP_F*(F_SAFE-f_all))).max()))
for lab,m in (('shallow (<1.0 cm) & narrow (<32 mm)',(dep_all<0.010)&(f_all<0.032)),('shallow & wide (>38 mm)',(dep_all<0.010)&(f_all>0.038)),('deep (>2.0 cm) & narrow',(dep_all>0.020)&(f_all<0.032)),('deep & wide',(dep_all>0.020)&(f_all>0.038))):
    print('   push on gripper output, %-36s n=%6d: mean %.3f min %.3f max %.3f'%(lab,m.sum(),-gate[m].mean(),-gate[m].max(),-gate[m].min()))
os.makedirs('/work/best_3',exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',fn),os.path.join('/work/best_3',fn))
notes_add='''
## Runs 81-103 (after second restart; kernel also restarted at run 95 -> toolkit rebuilt in run 96)
- R3 (roll-aware C3) rejected: roll term shrinks the 20-episode separation margin from 0.39 cm to 0.07 cm.
- Built a free-space closed-loop MODEL OF THE DATA (run 85-87, rebuilt 96): per-joint response dq=0.0025a+0.034qd (matches kp50 crit-damped), FK (0.43 mm), eef quats, lagged rel fields,
  finger half-gap follows integrated sign command (0.2/step) with ~3.6 step lag. Validated on seed 8 (orig weights: 2.88 vs 3.06 cm at touch); sd of hand-height error ~0.5 cm over 10-20 steps.
- Real arm motion is ~16% of commanded offset per step: descent 2.6 mm/step (p10 1.7, p90 3.8) before touch.
- Carton WIDTH unchanged in target (lifted-grasp half-gap ratio target/train 1.00 on matched seeds); only height 0.77x.
- Timelines (run 88): failures touch at depth <=1.53 cm below top with half-gap 20.7-29.7 mm; successes >=1.75. Max depth 3.3 cm (palm on top), benign: 11/12 success when deep with wide fingers.
- C3 (depth-only, fingers forced fully open) PROBLEM found by model: static open fingers slow the dive and the lift macro can fire before release (seed 8, a recorded success, aborts);
  on 100 short-carton approaches: 0% shallow, 6% good, 77% palm-first, 17% abort.
- NEW FIX D2 (saved run 103, /work/best_3): two-condition interlock. h0[229]=tanh(250(eef_z-top_z+0.014)); h0[75]=tanh(500(0.035-half_gap)); h1[190]=tanh(3(h0_229+h0_75-1));
  gripper out += -5(1+h1_190). Blocks closing only when site shallower than ~1.45 cm below top AND half-gap < 35 mm. Old roles of units 229,75 (h0) and 190 (h1) mean-ablated into b1,b2.
  Model, 100 short-carton approaches: 0% shallow, 72% good, 26% palm-first, 2% abort; half-gap never < 32.3 mm while crossing the top (orig: < 30 mm in 87%).
  20 recorded target approaches: 0 abort, 0 shallow; all 10 failures -> closing at 2.2-3.8 cm. Carton +-8 mm: same. Tall (train) carton: 60% good, 39% palm-first, 1% abort.
  Side effects (single step): hold lifted flips 0.0%; hold near floor close frac 0.88->0.865 (target); placed/hover 0.47->0.41; arm |da| mean 0.01-0.02.
- Width threshold bounds: >=34-35 mm (dither floor 32.3 must clear 29.7 mm top-landing gaps), <36 mm (aborts 8% at 36, 13% at 37). Depth d0 0.013-0.016 compared; 0.016 -> more palm-first.
'''
with open('/work/notes.md','a') as fh: fh.write(notes_add)
print(sorted(os.listdir('/work')), sorted(os.listdir('/work/best_3')))
```