HYPOTHESIS: The target gripper's integrated command moves about 2.5x slower. Closing contact therefore comes later, and the finger-speed "brake" releases the carry too early, which tips the carton. Opening has a 10–16-step dead time, during which the arm keeps sweeping, so cartons opened near the compartment's -x edge land outside.

My last reply went wrong. Instead of one ```python block, I sent a long run of shell commands, including a duplicated, pointless series of `echo`/`ls` calls. That is not this task's interface, so none of them ran: no output came back and the notes append was not written. Nothing changed in /work, the edit is still "none", and the code-run count is unchanged. I'll keep to one python block per reply.

What run 81 showed: after the open command, a7 sits at about -1, but the target gap stays flat for 10–16 steps and only then opens. This is a dead time consistent with an integrated, rate-limited gripper command; that integrator model is a remembered assumption I'm checking against the data. E1 leaves a7 and arm drive unchanged there, because finger velocity is zero during the dead time. So the release failures need their own fix, most likely an earlier open command, i.e. anticipating the longer dead time.

This run does three things:
- It writes the run-81 finding to the notes.
- For matched seeds in both environments, it measures where the carton is at the open command and at release, to see whether seeds 4 and 17 open unusually far toward -x.
- It splits the drop in a7's pre-activation over the 15 steps before the open command into per-unit contributions, to find the release pathway.

If the drop comes from a few height- or position-sensitive units, that supports a targeted release-lead edit. If it is spread across many units, a lead edit would be less clean, and I'd weigh an arm-hold alternative instead.

```python
with open('/work/notes.md','a') as f:
    f.write("\n- Run 81: after open cmd (a7~-1 held) target gap stays FLAT ~10-16 steps then opens -> dead time, consistent with integrated gripper cmd "
            "(ASSUMPTION from memory: robosuite current_action += speed*sign(a7), clipped +-1; slower speed in target). "
            "E1 does not change a7/arm drive in release window (finger vel 0 in dead time) -> release needs separate fix.\n")
def rel_info(d, e):
    o, a, ph = d['obs'][e], d['actions'][e], d['phases'][e]
    t0 = open_cmd(o,a,ph)
    if t0 < 0: return None
    r = np.where(~ph[t0:,1])[0]; r = t0 + (r[0] if len(r) else 0)
    return t0, r, o[t0,7:9], o[r,7:9], d['obs'][e][-1,7:10]
tseeds = list(tg['seed'])
print("seed | TRAIN open x,y  rel x,y  delay | TARGET open x,y  rel x,y  delay")
for e,s in enumerate(tseeds):
    it = rel_info(tr, int(s)); ig = rel_info(tg, e)
    f = lambda i: "   --" if i is None else f"({i[2][0]:+.3f},{i[2][1]:+.3f}) ({i[3][0]:+.3f},{i[3][1]:+.3f}) {i[1]-i[0]:3d}"
    print(f"{s:3d} | {f(it)} | {f(ig)}")
# train-wide stats
D=[]
for e in range(tr['obs'].shape[0]):
    i = rel_info(tr,e)
    if i: D.append([i[1]-i[0], *i[2], *(i[3]-i[2])])
D=np.array(D); print("train n",len(D),"delay med",np.median(D[:,0]),"open x pctl",np.round(np.percentile(D[:,1],[10,50,90]),3),
      "drift dx,dy med",np.round(np.median(D[:,3:5],0),3))
# a7 pre-activation decomposition over the 15 steps before open cmd (train)
contrib=[]
for e in range(tr['obs'].shape[0]):
    o,a,ph=tr['obs'][e],tr['actions'][e],tr['phases'][e]; t0=open_cmd(o,a,ph)
    if t0<15: continue
    _,_,_,_,h1,out = policy_forward(W0o, o[[t0-15,t0]])
    contrib.append(W0o['W2'][7]*(h1[1]-h1[0]))
C=np.array(contrib); m=C.mean(0)
idx=np.argsort(m)[:12]
print("total dz7 mean",m.sum().round(2),"| top negative units:",[(int(i),round(float(m[i]),2)) for i in idx])
print("share of drop from top 5:",(m[idx[:5]].sum()/m[m<0].sum()).round(2))
```