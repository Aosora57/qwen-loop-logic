"""GPU inference for fresh text. No labels. Only needs Qwen and the selected adapter weights."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from predict import choose_device,validate
if __name__=='__main__':choose_device()
from loop import Loop
from all_layers import Every
from runtime import prefix,dynamic
from policy import D,read
from deep import *
from joint import Joint
@torch.no_grad()
def solve(reqs,seed,joint=False):
    tok,lm=base()
    net=Every(lm);restore(net,D/f'L28-r16-s{seed}.pt');net.eval()
    loop=Joint(lm) if joint else Loop(lm)
    kind='joint' if joint else 'loop6'
    restore(loop,D/f'{kind}-s{seed}.pt');loop.eval()
    threshold=read(HERE/('joint_rules.json' if joint else 'rules.json'))['policies']['stable_gap_screen']['threshold']
    result=[]
    for req in reqs:
        seq=prepare([validate(req)],tok)[0][0]
        tokens=torch.tensor([seq],device='cuda');ends=torch.tensor([len(seq)-1],device='cuda')
        if not joint:h=prefix(lm,tokens)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            original=lm.model(input_ids=tokens,use_cache=False).last_hidden_state[0,-1]
            single=net(tokens,ends)
            if joint:h=loop.pre(tokens)
            trace=loop(tokens if joint else h,ends,8)
            early,cost=dynamic(loop,h,ends,threshold)
        raw=original.float()@lm.lm_head.weight[32:36].float().T
        assert int(early.argmax(-1).item())==int(trace[0,cost.item()-1].argmax().item())
        result.append(dict(raw=raw.tolist(),tuned=single[0].tolist(),loops=trace[0].tolist(),exit=int(cost.item())))
    return result
if __name__=='__main__':
    from contextlib import redirect_stdout
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--joint',action='store_true')
    params=p.parse_args();torch.set_num_threads(3)
    req=json.load(sys.stdin)
    with redirect_stdout(sys.stderr):response=solve([req],params.seed,params.joint)
    print(json.dumps(response[0]))
