HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the standing misses are a general weakness of the policy with the body frozen, largest near full reach.

Under-reaching far goals is a general pattern rather than something special about goal 0. Of 22 new goals beyond 0.9 m from the shoulder only 5% succeed, with the fingertip short and about 3.5 cm high, and goal 0 sits at 0.97 m. One physical explanation can be tested directly. The policy keeps commanding a lower, tilted body and reads those commands back in its action history, as if the body would follow, but the body is frozen. I will make it read the body-command history as what the body actually does (the nominal command, pitch 0, roll 0, height action +1) and see whether the static error shrinks across goals.

```python
def edit_bodyhist(W, val=(0.0,0.0,1.0), keep=0.0, frames=range(10)):
    W={k:v.copy() for k,v in W.items()}
    val=np.array(val)
    for m in frames:
        c=[150+9*m+6,150+9*m+7,150+9*m+8]
        W['b0']=W['b0']+(1-keep)*(W['W0'][:,c]@val)
        W['W0'][:,c]*=keep
    return W
def static_eval2(W,label):
    w=slice(350,400)
    o=simulate_tr(W, init=init_new, idx=np.arange(200), noise=0.0); e=Gn-fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(200)])
    r=np.linalg.norm(Gn-sh,axis=1); en=np.linalg.norm(e,axis=1)
    o1=simulate_tr(W, noise=0.0); e1=o1['D'][w].mean(0); sc=score_tr(o1)
    o4=simulate_tr(W, init=init_tg, idx=np.arange(4), noise=0.0); e4=o4['D'][w].mean(0)
    far=r>0.9
    print(f"{label:34s} new200 succ {score_tr(o).sum():3d} med {np.median(en):.3f} p75 {np.percentile(en,75):.3f} far med {np.median(en[far]):.3f} mean z {e[:,2].mean():+.3f} | train100 succ {sc.sum()} | 4 goals {np.round(e4,3)} | body act mean {np.round(o1['A'][w].mean((0,1))[6:],2)}")
static_eval2(Dw,'D')
static_eval2(edit_bodyhist(Dw,(0,0,1)),'D + body hist -> nominal (0,0,1)')
static_eval2(edit_bodyhist(Dw,(0,0,0)),'D + body hist -> zero')
static_eval2(E13,'D+err1.3')
static_eval2(edit_bodyhist(E13,(0,0,1)),'D+err1.3 + body hist nominal')
static_eval2(edit_bodyhist(Dw,(0,0,1),keep=0.5),'D + body hist half to nominal')
```