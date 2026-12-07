HYPOTHESIS: unknown

The target environment is only mildly worse on the surface: 17/20 successes against 18/20 on the same initial states in training, and the failures are different episodes (1, 5, 14 fail in target; 9, 11 fail in training). Episode 1 opens to 0.303 then falls back to 0.271, while 5 and 14 never turn the handle fully, so there may be more than one symptom. Several target successes also end with slightly smaller hinge angles (0.39 vs 0.40), hinting at something systematic such as a door that resists or springs back. I now want to find the physical difference, so I will compare matched episodes step by step: when trajectories first diverge, how joints respond to the same actions (joint displacement per unit action), and the timing of handle turn and door opening. A consistent difference in joint response per action would point to actuation; a difference only after contact with the handle or door would point to door or latch dynamics.

```python
def first_div(i, thr=1e-6):
    d = np.abs(To[i]-Go[i]).max(axis=1)
    idx = np.where(d>thr)[0]
    return idx[0] if len(idx) else -1
print('first step where obs diverge (matched eps):', [first_div(i) for i in range(20)])
print('first step where actions diverge:', [int(np.where(np.abs(Ta[i]-Ga[i]).max(axis=1)>1e-6)[0][0]) if (np.abs(Ta[i]-Ga[i]).max()>1e-6) else -1 for i in range(20)])

# which obs fields differ at step 1, 2, 5
for t in [1,2,3,5,10]:
    d = np.abs(To[:20,t]-Go[:,t])
    print('t',t, {k: float(d[:,s].max().round(5)) for k,s in OBS_FIELDS.items()})

# joint response: dq over one step vs action, early steps (free motion)
def resp(O, A, T=slice(0,30)):
    q = O[:,:,14:21]
    dq = q[:,1:]-q[:,:-1]
    a = np.clip(A[:,:-1,:7],-1,1)
    return dq[:,T], a[:,T]
dqt, at = resp(To[:20], Ta[:20]); dqg, ag = resp(Go, Ga)
print('\nmean |dq| per joint, first 30 steps: train', np.abs(dqt).mean((0,1)), '\n target', np.abs(dqg).mean((0,1)))
print('mean |a| per joint, first 30 steps: train', np.abs(at).mean((0,1)), '\n target', np.abs(ag).mean((0,1)))

# timing
def t_first(x, thr):
    idx = np.where(x>thr)[0]
    return idx[0] if len(idx) else -1
rows=[]
for i in range(20):
    rows.append(dict(ep=i,
      tr_t_d05=t_first(-np.linalg.norm(To[i,:,10:13],axis=1), -0.05), tg_t_d05=t_first(-np.linalg.norm(Go[i,:,10:13],axis=1), -0.05),
      tr_t_h1=t_first(np.abs(To[i,:,13]),1.0), tg_t_h1=t_first(np.abs(Go[i,:,13]),1.0),
      tr_t_hinge01=t_first(To[i,:,6],0.1), tg_t_hinge01=t_first(Go[i,:,6],0.1),
      tr_t_hinge03=t_first(To[i,:,6],0.3), tg_t_hinge03=t_first(Go[i,:,6],0.3)))
print(pd.DataFrame(rows).to_string(index=False))
```