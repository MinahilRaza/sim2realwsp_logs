HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error is a tip-too-high bias tied to the body motion the policy commands but never receives.

Perturbing what the network reads confirms a causal link. Reading the height or roll command 0.2 lower moves the settled tip down and cuts the median error over new goals from 3.1 to about 2.3 cm, while reading them higher makes it worse. Across goals the arm makes up most of the missing body motion itself and leaves about 8% (tip about 2 cm high). Two explicit corrections are possible: a constant virtual goal slightly below the true one, or a correction proportional to the commanded body displacement, computed from the geometry and the action history. I will compare both against no correction on library goals, new goals and the four recorded goals.

```python
def edit_vgoal(W, c):
    # network perceives the goal shifted by c (m): target_b -> target_b + c, err5 -> err5 + 5c, in every frame
    W={k:v.copy() for k,v in W.items()}; c=np.array(c,float)
    for h_ in range(6):
        W['b0']=W['b0']+W['W0'][:,cols_of('tgt',[h_])]@c + W['W0'][:,cols_of('err',[h_])]@(5*c)
    return W
def edit_bodycomp(W, g, p_nom=(0.8,0.0,0.15), use_frames=range(10)):
    # err5 (read) = err5 + 5 g * d(a_body), d = linearised fingertip displacement the commanded body pose would cause
    W={k:v.copy() for k,v in W.items()}
    px,py,pz=p_nom
    J_=np.array([[0.18*pz, 0.0, 0.0],[0.0,-0.2*pz,0.0],[-0.18*px,0.2*py,0.085]])  # d(disp)/d(a_pitch,a_roll,a_height)
    off=np.array([0.0,0.0,0.35+0.085-0.52])
    Esum=sum(W['W0'][:,cols_of('err',[h_])] for h_ in range(6))
    for m in use_frames:
        c=[150+9*m+6,150+9*m+7,150+9*m+8]
        W['W0'][:,c]+=Esum@(5*g*J_)/len(use_frames)
    W['b0']=W['b0']+Esum@(5*g*off)
    return W
def static3(W,label):
    w=slice(350,400)
    o=simulate_tr(W, init=init_new, idx=np.arange(200), noise=0.0); en=np.linalg.norm(Gn-fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(200)]),axis=1); ez=(Gn-fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(200)]))[:,2]
    o1=simulate_tr(W, noise=0.0); e1=o1['D'][w].mean(0); sc=score_tr(o1)
    o4=simulate_tr(W, init=init_tg, idx=np.arange(4), noise=0.0); e4=o4['D'][w].mean(0)
    lib=e1[tr['goal_id']<0]; far=np.linalg.norm(Gn-sh,axis=1)>0.9
    print(f"{label:26s} new200 succ {score_tr(o).sum():3d} med {np.median(en):.3f} p75 {np.percentile(en,75):.3f} far med {np.median(en[far]):.3f} z {ez.mean():+.3f} | lib succ {sc[tr['goal_id']<0].sum()}/96 p90 {np.percentile(lib,90):.3f} max {np.sort(lib)[-5]:.3f} | 4 goals {np.round(e4,3)}")
static3(E13,'D+err1.3')
for c in [0.015,0.03]:
    static3(edit_vgoal(E13,(0,0,-c)), f'+ vgoal z -{c}')
for g in [0.05,0.1,0.2]:
    static3(edit_bodycomp(E13,g), f'+ bodycomp g={g}')
static3(E15,'D+err1.5')
static3(edit_vgoal(E15,(0,0,-0.02)),'D+err1.5 vgoal z -0.02')
static3(edit_bodycomp(E15,0.1),'D+err1.5 bodycomp 0.1')
```