HYPOTHESIS: The target differs from training only in its pot-position sensor: a constant +0.0099 m world-x bias plus σ≈2.9 mm white noise on all pot-derived inputs. The policy servos onto the biased handle positions and closes about 0.8 cm off, causing missed and insecure grasps; fix A (exact input-side bias cancellation in b0) removes the cause.

The comparison table singles out fix A. It is the only candidate that reproduces the ideal bias-free actions in the target (residual 0 vs 0.070 rms in the approach for the unedited policy) and removes all bias-induced gripper sign flips (0.92% of steps for the unedited policy, 0% with A). Partial input correction D leaves 0.019 rms, output compensation B 0.048, and gain attenuation C 0.033. In the training environment A changes the actions by 0.070 rms, the mirror image of the original's target error: there the fixed policy sees a -1 cm offset. That is the expected price, since a memoryless network cannot tell the two environments apart from one frame. As a last residual-risk estimate for the noise that fix A cannot remove, I will measure on training states with simulated 2.86 mm noise how often the gripper command changes sign and how large the arm-action jitter is, by phase. Then I will verify that the submitted edit is exactly fix A and update the notes. A sign-flip rate of about 1% or less, filtered by the ~11-step finger time constant, would support predicting near-training success for fix A.

```python
rng=np.random.default_rng(5)
On = perturb(Otr, np.zeros(3), 0.00286, rng)
A_n = policy_act(W_orig, On)
for nm,m in [('approach',appr_tr),('both grasped',held_tr),('all',np.ones(len(Otr),bool))]:
    flip = 100*np.mean(np.sign(A_n[m][:,[7,15]])!=np.sign(A_tr_orig[m][:,[7,15]]))
    print(f'{nm:13s} noise-only: gripper sign flips {flip:.2f}% | arm rms jitter {rms(A_n[m][:,list(range(7))+list(range(8,15))]-A_tr_orig[m][:,list(range(7))+list(range(8,15))]):.4f} | grip rms jitter {rms(A_n[m][:,[7,15]]-A_tr_orig[m][:,[7,15]]):.4f}')
# finger low-pass: equivalent finger set-point jitter after first-order filter (pole 1-0.0876)
pole = 1-0.0876; gain = 0.00181
print('finger position jitter from white cmd noise (mm):', round(1000*gain*0.03*np.sqrt(1/(1-pole**2)),3))
# verify submitted edit
print('edited tensors:', edited(), ' b0 equals fix A:', np.array_equal(load('b0'), W_A['b0']), ' other tensors untouched:', all(np.array_equal(load(k), W_orig[k]) for k in NAMES if k!='b0'))
notes += """
## Edits (runs 19-25)
- FIX A (SUBMITTED, saved run 19, copy /work/best_1): b0 <- b0 - W0[:, [0,7,10,13,16]] @ (0.0099 / sd[cols]). Input-pathway edit: cancels the sensor's +0.0099 m world-x bias on pot_pos, handle0/1_xpos, gripper0/1_to_handle0/1. Exact: edited(obs) == original(obs - bias) to 1e-7 on all 60k recorded states (x-columns never clipped).
- Localisation of bias pathway: g1h1 x 49%, g0h0 x 31%, pot_pos x 17%, handle xpos ~3%.
- Alternatives (target rms err vs bias-free ideal, approach/held): none 0.070/0.059; A 0/0; D (relative fields only) 0.019/0.017; B (constant b2 compensation) 0.048/0.037; C (A + 0.9 gain on pot inputs) 0.033/0.034. Train-env action change: A 0.070/0.059 (sees -1 cm there; reported only).
- Noise (cannot be removed by a memoryless net): eef divergence from noise <~0.1-0.2 cm by t=25 vs 0.7-0.8 cm bias drift; gain attenuation is a bad trade (rejected).
- No physical change: free-motion & holding dynamics, gravity load terms, late-hold actions all match.
- Expected: target success ~ training success with small noise penalty (~80-85%, vs est. ~75% unedited); training env likely drops to ~ the unedited target level.
"""
open('/work/notes.md','w').write(notes)
```