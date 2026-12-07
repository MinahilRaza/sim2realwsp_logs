HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. A gated gripper-opening edit through the policy's own "handle engaged" unit (second-layer unit 248) addresses this directly.

In the late-stage failures both candidates turn stalled states into strong pull drives:
- **Episode 0** (door stuck at 0.16): A gives pull drive 1.2-1.6 where the original gives -0.3 to 0.8.
- **Episode 7** (door pushed back): A holds 1.0-1.7 through t = 250, whereas the original goes negative (-0.29, -1.32).

They differ when the gripper is away from the lever (episode 3, t = 250-290, distance 0.06-0.07 m, handle at about 0). A leaves the policy's re-approach unchanged, but B adds a blind turning push of 1.2-1.3. That makes B more of an override and A more faithful to the learned behaviour.

I am saving these results to the notes now. Then I will check A's robustness before saving it:
1. The distribution of A's set point and drive across all target turning states, broken down per episode.
2. How often A flips the gripper sign in training and target approach states, which should be rare.
3. How its strength choices (δ 0.4 / 0.6 / 0.8) trade side effects against margin.

```python
open('/work/notes.md','a').write("""
## Candidate fixes (runs 65-71), offline closed-loop eval (finger set point = where gripper cmd crosses 0; arm actions there)
- Global b2[7] shift: changes approach gripper sign pattern (closing 79%->17% at -0.6) -> rejected.
- Phase units: h1[248] approach -0.99, engage -0.75, turn +0.59 (target turn +0.71; on already at hq>0.01), pull +0.95, open +0.99. h1[2] similar but ramps slowly, open -0.37.
- A = gripper gate: W2[7,j] -= d, b2[7] += d*mean_approach(h1_j). A248 d=0.6: tg turn set point .019->.04, turn drive .28->.91, tg pull .37->1.25 (pull dir), approach/engage unchanged. cos(actions, train NN) turn .18->.60, pull .23->.57.
- B = arm feedforward via h1[2] (W2[:7,2] += k*deficit/dh): k=1 tg turn 1.20, pull 1.13, but adds blind push when gripper away from lever (ep3 t250-290) and inflates train open-phase push -> more override-like.
- Late failures: ep0 stuck door (pull drive orig -0.3..0.8 -> A 1.2-1.6), ep7 door pushed back (orig -1.3 -> A 0.57-1.7).
""")
def sign_flip(Wd, X):
    a0=policy_forward(W0,X)[5][:,7]; a1=policy_forward(Wd,X)[5][:,7]; return (np.sign(a0)!=np.sign(a1)).mean()
for d in [0.4,0.6,0.8]:
    Wd=gate_edit(248,d)
    fl={k:round(float(sign_flip(Wd,X)),3) for k,X in [('tr_appr',otr[lab_tr=='approach']),('tg_appr',otg[lab_tg=='approach']),('tr_eng',otr[lab_tr=='engage']),('tg_eng',otg[lab_tg=='engage']),('tr_open',otr[lab_tr=='open'])]}
    # per-episode target turning closed-loop drive
    per=[]
    for e in range(20):
        Xe=otg[e][lab_tg[e]=='turn']
        if len(Xe)<20: per.append(np.nan); continue
        Xe=Xe[np.random.default_rng(e).choice(len(Xe),min(150,len(Xe)),replace=False)]
        per.append((cl_actions(Wd,Xe)@u).mean())
    print(f'd={d}: sign flips {fl}\n   per-episode target turn drive {np.round(per,2)}')
per0=[]
for e in range(20):
    Xe=otg[e][lab_tg[e]=='turn']
    if len(Xe)<20: per0.append(np.nan); continue
    Xe=Xe[np.random.default_rng(e).choice(len(Xe),min(150,len(Xe)),replace=False)]; per0.append((cl_actions(W0,Xe)@u).mean())
print('orig per-episode target turn drive', np.round(per0,2))
```