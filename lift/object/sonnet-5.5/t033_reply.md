HYPOTHESIS: the main target failure is the fingertips landing on the cube top, which causes premature closing and missed grasps. It is a geometric effect: the 17% larger cube leaves less lateral clearance for a yawed cube, and the original policy sits at a lateral offset of 7 ± 5 mm at the crossing height. Scaling its g2c y reading by m moves that lateral equilibrium to about y/m. The root solves confirm this: m = 2 halves it and m = 3 divides it by three. The margin then improves sharply.

The root solve says the policy's y command is already about zero at the recorded offsets (actual y ≈ y_eq for most episodes), so the original policy is satisfied with an offset that is too large for the bigger cube. The predicted equilibrium margins improve: the fraction with negative margin goes from 45% (orig) to 25% (m = 2) and 5% (m = 3), with a worst case of -0.0013 m at m = 3. One cost shows up in the earlier test: scaling the reading raises a_grip in the descent by +0.14 (m = 2) and +0.25 (m = 3), because the unconverged y offset is read as larger. I need to know whether that creates new sign flips (early closing) at 2-4 cm above the cube centre. I'll compare P(a_grip > 0) at the recorded descent states in distance bins for the original policy, m = 2, 2.5, 3, and m combined with the cube-height correction E1.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def W_scale_y2(Wd, m):  # pivot at normalisation mean (no bias change)
    Wn={k:v.copy() for k,v in Wd.items()}; Wn['W0'][:,8]=m*Wd['W0'][:,8]; return Wn
cands = {'orig':Wo, 'm2':W_scale_y2(Wo,2.0), 'm2.5':W_scale_y2(Wo,2.5), 'm3':W_scale_y2(Wo,3.0),
         'E1+m2':W_scale_y2(make_E1(Wo),2.0), 'E1+m3':W_scale_y2(make_E1(Wo),3.0)}
# all descent states up to 1 step before closing, target (20 eps) and train (100 eps)
def pre_close_states(o, eps):
    out=[]
    for e in eps:
        w=o[e,:,56]-o[e,:,57]; tc=30+np.argmax(w[30:]<0.075)
        out.append(o[e,30:tc+1])
    return np.concatenate(out)
for envn,o,n in [('target',o_tg,20),('train',o_tr,100)]:
    S = pre_close_states(o, range(n)); dist=-S[:,9]
    print('====',envn,'n states',len(S))
    print('dist bin       ', ' | '.join('%-8s'%k for k in cands))
    for lo,hi in [(0.04,0.06),(0.03,0.04),(0.025,0.03),(0.02,0.025),(0.015,0.02),(0.01,0.015),(0.0,0.01)]:
        m=(dist>=lo)&(dist<hi)
        vals=[ (policy_act(Wc,S[m])[:,7]>0).mean() for Wc in cands.values() ]
        print('[%.3f,%.3f) n=%4d'%(lo,hi,m.sum()), ' | '.join('%.3f   '%v for v in vals))
    # mean a_grip over states with 0.02<dist<0.04
    m=(dist>=0.02)&(dist<0.04)
    print('mean a_grip in [0.02,0.04):', ' | '.join('%.3f'%policy_act(Wc,S[m])[:,7].mean() for Wc in cands.values()))
```