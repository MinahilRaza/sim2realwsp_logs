HYPOTHESIS: The target gripper's integrated command runs about 3x slower, which causes two failures. On release, cartons are let go about 13 steps later along the -x sweep; when the policy's open decision also lingers (seeds 4 and 17), they fall past the compartment edge. On closing, the finger-speed brake on carry onset is under-read, so the arm carries before the grasp is secure.

With landing offsets calibrated in each environment, the release model is now fully consistent with the recorded target outcomes. At c=0 it predicts 6 of 8 inside, with seeds 4 and 17 outside, exactly as recorded.

The unit-235 gated lead fixes both release failures:
- At c=1.0, seeds 4 and 17 open 16–18 steps earlier and land at x≈-0.06. That is inside, but with only about 3.5 cm margin.
- At c=1.5, they land at x≈-0.01 and all 8 are inside with good margins.
- At c=2.0, seed 15 opens 39 steps early and lands short (y=-0.017). So the safe range has a cliff somewhere between 1.5 and 2.0.

Mechanism: the gate mostly removes the long lingering of z7 at +0.5 to +1.7 while the carton crosses the compartment. Successes shift only 1–6 steps.

Before choosing c, I need two things:
- Training-environment landings with the correct training offset. The fast gripper there punishes early opens most.
- A margin measure: the smallest edited z7 between lift and 15 steps before the original open command, across all episodes. This shows how close each c comes to a spurious early open.

I'll take the largest c whose margins stay clearly positive in both environments. I'm also writing the release findings to notes.

```python
with open('/work/notes.md','a') as f:
    f.write("""
- Run 84-87: integrator gripper model fits release timing (train s~0.07/step, target s~0.045, mean err 1-1.5 steps; delays open-cmd->fingers move: train 4-7, target 16-22).
  Only-a7-row edits leave arm actions identical -> recorded traj valid until predicted (earlier) release = exact offline check up to integrator model.
  Landing offsets @tf+2: train (-0.017,+0.025), target (+0.015,+0.021). Model at c=0 reproduces target outcomes (6/8 in, s4,s17 out).
  R235 gated lead (z7 += -c*(u235+0.99)): target c=1.0 8/8 in (s4,s17 x~-0.06), c=1.5 8/8 in (x~-0.01), c=2.0 s15 opens 39 steps early -> out.
""")
def margin_stats(name, c):
    d,eps,s,uc=P[name]; mins=[]; inn=0; n=0; early=0
    for e in eps:
        o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph)
        lf=d['phase_first_step'][e][2]
        if t0<0 or lf<0: continue
        tf_rec=finger_open_step(o,t0)
        if tf_rec<0: continue
        h1=H1[(name,e)]; z7=h1@W0o['W2'][7]+W0o['b2'][7]-c*(h1[:,235]+0.99)
        if t0-15>lf: mins.append(z7[lf:t0-15].min())
        tf,_=pred_open2(np.clip(z7,-1,1),d['phase_first_step'][e][1],tf_rec,s,uc)
        xy=o[min(tf+2,499),7:9]+LANDE[name]; n+=1; inn+=inside(xy)
        if tf < tf_rec-12: early+=1
    mins=np.array(mins)
    return n,inn,early,mins
for c in [0,0.75,1.0,1.25,1.5]:
    for name in ['TRAIN','TARGET']:
        n,inn,early,mins=margin_stats(name,c)
        print(f"c={c:.2f} {name:6s} landed-in {inn}/{n}  opens>12 steps early {early}  min z7 (lift..t0-15): n={len(mins)} p0 {mins.min():+.2f} p10 {np.percentile(mins,10):+.2f} p50 {np.median(mins):+.2f}  #<0.3: {(mins<0.3).sum()}")
```