HYPOTHESIS: the larger target cube is heavier (about 0.041 kg more, matching the cube scaled up at equal density). The policy holds position with a proportional "spring" and no integral action, so the extra weight settles the hand about 6 mm lower, and that is what pushes the cube close to the 0.84 m threshold.

Run 23 shows that the extra mean joint action in the target hold is proportional to J_z (correlation 0.969), and the implied extra payload is Δm ≈ 0.041 kg. Scaling the cube by 1.17 at constant density would give 1000·(0.0486³ − 0.0414³) ≈ 0.044 kg, which matches. The policy's restoring gain is -0.62 mm/step of command per mm of height. The extra weight acts like a downward command bias of 3.55 mm/step, which gives a steady-state sag of 3.55/0.62 ≈ 5.7 mm, close to the 7 mm observed. This explains the hold-phase problem as a load-induced sag. To compensate it, I need a signal for "cube in hand". I'll look for hidden units that separate approach, grasp and hold cleanly in both environments (units that stay active whether or not the width reading is shifted), and check that the early-closing correction behaves as intended.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
# phase masks per episode (train clean eps, target clean eps)
def phase_states(o, eps):
    P={'approach':[], 'descent':[], 'closing':[], 'liftup':[], 'hold':[]}
    for e in eps:
        w=o[e,:,56]-o[e,:,57]; tc=40+np.argmax(w[40:]<0.07)
        if w[tc]>=0.07 or tc+150>=500: continue
        P['approach'].append(o[e,25:60]); P['descent'].append(o[e,60:tc-3]); P['closing'].append(o[e,tc-2:tc+4])
        P['liftup'].append(o[e,tc+4:tc+25]); P['hold'].append(o[e,tc+40:tc+150])
    return {k:np.concatenate(v) for k,v in P.items()}
PS_tr = phase_states(o_tr, good_tr[:40]); PS_tg = phase_states(o_tg, good_tg)
H = {}
for nm,PS in [('tr',PS_tr),('tg',PS_tg)]:
    for ph,O in PS.items():
        x,pre0,h0,pre1,h1,out = policy_forward(W, O)
        H[(nm,ph)] = (h0,h1)
        print(nm, ph, O.shape[0])
# score each layer-1 unit: hold mean vs approach/descent mean, using both envs
def sep(layer):
    sc=[]
    for u in range(256):
        m_h_tr=H[('tr','hold')][layer][:,u].mean(); m_h_tg=H[('tg','hold')][layer][:,u].mean()
        m_a=np.concatenate([H[('tr','approach')][layer][:,u],H[('tr','descent')][layer][:,u],H[('tg','approach')][layer][:,u],H[('tg','descent')][layer][:,u]])
        sd = np.concatenate([H[('tr','hold')][layer][:,u],H[('tg','hold')][layer][:,u]]).std()
        sd_a = m_a.std()
        gap = min(m_h_tr,m_h_tg)-m_a.mean() if m_h_tr>m_a.mean() else max(m_h_tr,m_h_tg)-m_a.mean()
        sc.append((u, gap, sd, sd_a, m_h_tr, m_h_tg, m_a.mean()))
    return np.array(sc)
for layer,nm in [(0,'layer0'),(1,'layer1')]:
    S=sep(layer); score=np.abs(S[:,1])/(S[:,2]+S[:,3]+0.05)
    top=np.argsort(-score)[:8]
    print(nm,'top gate-like units: unit, gap, sd_hold, sd_app, hold_tr, hold_tg, app_mean')
    print(S[top])
```