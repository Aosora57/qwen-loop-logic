"""Compare 93 one-at-a-time inferences with the saved batch logits. Inference only sees text."""
from try_question import solve
from policy import D,read,pieces,read_traj,choose,signals,put,HERE
import torch,numpy as np
if __name__=='__main__':
    parts=pieces();torch.set_num_threads(3)
    keys=['exam','extra']
    qs=parts['exam']+parts['extra']
    response=solve([{k:q[k] for k in ('text','question','options')} for q in qs],42,True)
    raw=np.concatenate([read(HERE.parent/'results'/f'choices-{k}.json')['views']['0123']['raw'] for k in keys])
    single=np.concatenate([read(D/'L28-r16-s42.json')['pred'][k] for k in keys])
    joint=np.concatenate([read_traj(k,[42],'joint') for k in keys],axis=1)
    threshold=read(HERE/'joint_rules.json')['policies']['stable_gap_screen']['threshold']
    idx=choose(signals(joint[:,:,:4])['stable_gap'],threshold)[0]
    stored={'raw':raw,'tuned':single,'exit':joint[0,np.arange(len(qs)),idx]}
    result={}
    for key,arr in stored.items():
        a=arr.argmax(-1)
        b=np.array([out[key] if key!='exit' else out['loops'][out['exit']-1] for out in response]).argmax(-1)
        flip=[qs[i]['example_id'] for i in np.where(a!=b)[0]]
        result[key]=dict(n=len(qs),changed=len(flip),ids=flip)
    result['responses']=response
    put('single_check.json',result)
    print({k:v for k,v in result.items() if k!='responses'})
