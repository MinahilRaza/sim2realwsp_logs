HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

Running the whole approach from the first close command gives the same picture as the shorter rollouts. With the saved interlock, the 20 target approaches show 0% shallow, 80% good, 20% palm first and no aborts; the 100 short-carton approaches show 0% shallow, 79% good, 19% palm first, 1% abort and 1% still approaching. The original closes too shallow in 94–100% of them. The closure comes a median of 2 steps after the recorded first touch in the target episodes, and alignment at closure is no worse than the original's. So limiting the early dithering does not derail the approach.

I have no further check that would change the decision, so I will finish. This last run confirms that the tensors in /work/edited are identical to the copy in /work/best_3 and to a fresh construction with the stated parameters, lists exactly which entries differ from the original, and appends the final results to the notes.

```python
chk=cand_D(d0=0.014,f_safe=0.035,a=3.0)
for n in ('W0','b0','W1','b1','W2','b2'):
    e_=np.asarray(load(n),dtype=np.float64); b_=np.load('/work/best_3/%s.npy'%n).astype(np.float64); o_=load_original(n).astype(np.float64)
    ch=np.argwhere(np.abs(e_-o_)>0)
    desc=''
    if e_.ndim==2: desc='rows %s cols %s'%(sorted(set(ch[:,0].tolist()))[:6]+(['...'] if len(set(ch[:,0].tolist()))>6 else []),sorted(set(ch[:,1].tolist()))[:6]+(['...'] if len(set(ch[:,1].tolist()))>6 else []))
    print('%s: edited==best_3 %s | edited==fresh construction (max diff %.1e) | shape ok %s dtype %s | changed entries %d %s'%(n,bool(np.array_equal(e_,b_)),np.abs(e_-chk[n]).max(),e_.shape==o_.shape,load(n).dtype,len(ch),desc))
print('W0[229] nonzero inputs:',np.nonzero(np.asarray(load('W0'))[229])[0].tolist(),'| W0[75] nonzero inputs:',np.nonzero(np.asarray(load('W0'))[75])[0].tolist())
print('W1[190] nonzero inputs:',np.nonzero(np.asarray(load('W1'))[190])[0].tolist(),'values',np.asarray(load('W1'))[190,[75,229]],'b1[190]',np.asarray(load('b1'))[190])
print('W2[:,190]:',np.asarray(load('W2'))[:,190],'| b2 change:',np.round(np.asarray(load('b2'))-load_original('b2'),4))
print('b1 change from mean ablation: max |d| %.4f'%np.abs(np.asarray(load('b1'))-load_original('b1'))[np.arange(256)!=190].max())
with open('/work/notes.md','a') as fh: fh.write('''
## Runs 104-110 (final checks of D2, the submitted edit)
- Horizontal alignment at delayed closure in-distribution: |fwd| med 0.43 p90 1.2 cm, |side| med 0.63 p90 1.6 cm (recorded train successes 0.36/1.1 and 0.48/1.5). Closure med 2-4 steps later than recorded first touch.
- Model-rate sensitivity (arm x0.8/x1.2, finger x0.8/x1.2): shallow <=1% always; palm-first 2%..59%; aborts 0..11% (slow arm).
- Target successes grip at 2.3-3.1 cm and reach max 2.4-3.4 cm before lift (6/10 >=3.1) -> palm-limit operation is the normal successful mode; kept d0=0.014.
- Seeds 25, 15 (lifted but failed): fingers pinched the carton top (half-gap 15-20 mm at depth <=1.5 cm), carton lost; policy retries after a drop.
- By hand tilt: no shallow/abort concentration for far cartons; more palm-first there (36-50%).
- Whole approach from first close command: target 20: 0/80/20/0; short-carton 100: 0/79/19/1 (+1 approaching). Original: 94-100% shallow.
- SUBMITTED: /work/edited == /work/best_3 == cand_D(d0=0.014, f_safe=0.035, a=3, c=10, kappa=250, kappa_f=500), saved in run 103.
''')
print(open('/work/notes.md').read()[-900:])
```