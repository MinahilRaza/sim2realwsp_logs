HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep. On closing, the fingers take about 14 steps instead of about 6, and the finger-speed-keyed closing behaviour is under-driven, so the hand moves before two-pad contact and tips the carton.

Run 95 shows candidate 1 is clean in the target environment:
- Carry-window gripper flips occur only in seeds 4 and 17, all toward open, with the carton at the approach to or over the compartment. That is the intended lead.
- Post-release flips are almost all toward open: the edit stops the policy re-closing an empty gripper. None toward close near the carton.
- Pre-close flips in the target number only 4.

The training environment shows some early-episode flips, because E1 over-reads its fast fingers. That is reported, not scored.

The weakest link is still the closing evidence for E1, which covers 8 of 10 target failures. This run checks it step by step. For the failing seeds, I print, per step from the first close command to step 16:
- the gap and finger speed;
- carton tilt;
- the intended world +y (carry) drive for original vs E1.

E1 is confirmed if the original policy's +y drive rises while the fingers are still moving (before contact) and before the tilt starts, and E1 suppresses it at those steps. If tilt starts before any +y drive, or E1 leaves the pre-tilt steps unchanged, the cause of tipping lies elsewhere (for example descent) and needs a different fix.

```python
def tilt_deg(q):
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    cz=1-2*(x*x+y*y); return np.degrees(np.arccos(np.clip(cz,-1,1)))
def wy_step(W,o,ts): return (0.05*policy_act(W,o[ts])[:,:7]@J.T*100)
for s in [0,9,14,18,22,3,21,10]:
    e=tseeds.index(s); o=tg['obs'][e]; tc=first_close(tg,e); ts=np.arange(tc,min(tc+17,500))
    mO=wy_step(W0o,o,ts); mE=wy_step(WC,o,ts); til=tilt_deg(o[ts,10:14])
    fv=np.abs(o[ts,62])+np.abs(o[ts,63])
    print(f"seed {s} first close {tc}")
    print("  gap  ",np.round(gap(o[ts])*100,1))
    print("  fvel ",np.round(fv*100,1))
    print("  tilt ",np.round(til,0))
    print("  +y O ",np.round(mO[:,1],1))
    print("  +y E ",np.round(mE[:,1],1))
    print("  z  O ",np.round(mO[:,2],1), "  z E", np.round(mE[:,2],1))
```