"""Live GPU inference on a new Chinese question. No answer or test files needed."""
import os,sys,json, argparse, subprocess, time
def choose_device():
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent/'RecurStudy'))
    from gpu_policy import select
    select()
def validate(req):
    if not isinstance(req,dict) or not isinstance(req.get('options'),list) or len(req['options'])!=4:raise ValueError('请提供四个选项')
    fields=[req.get('text'),req.get('question'),*req['options']]
    if any(not isinstance(t,str) or not t.strip() for t in fields):raise ValueError('题干、问句和四个选项均须填写')
    if sum(map(len,fields))>2600 or any('<|' in t for t in fields):raise ValueError('输入过长或含模型保留标记')
    return dict(text=fields[0],question=fields[1],options=fields[2:])

def run(payloads):
    choose_device()
    import torch
    from extract import base,prepare,extract
    from score import compare_models,weights,one
    from aligned import merge,Aligned
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    tok,lm=base()
    stats=weights('stats')
    nets=compare_models('cuda')
    aligned={}
    for s in (42,43,44):
        for depth in (1,3):
            net=Aligned(depth).eval().cuda()
            net.load_state_dict(weights(f'aligned{depth}-s{s}'));aligned[depth,s]=net
    orders=[[0,1,2,3],[1,2,3,0],[2,3,0,1],[3,0,1,2]]
    with torch.inference_mode():
        for req in payloads:
            started=time.monotonic()
            item=validate(req)
            four=[prepare([item],tok,order)[0] for order in orders]
            x,z=extract(lm,four)
            parts=[dict(x=x[j:j+1],z=z[j:j+1],order=o) for j,o in enumerate(orders)]
            vx,vz,_=merge(parts,stats,'cuda')
            pooled={f'aligned{d}-s{s}':m(vx,vz).cpu()[0].tolist() for (d,s),m in aligned.items()}
            combined=torch.tensor([pooled[f'aligned3-s{s}'] for s in (42,43,44)]).mean(0)
            raw=one(dict(x=x,z=z),nets,stats,'cuda')
            result={}
            for j,order in enumerate(orders):
                inv=torch.tensor(order).argsort()
                result[''.join(map(str,order))]={k:v[j,inv].tolist() for k,v in raw.items()}
            torch.cuda.synchronize()
            yield dict(views=result,aligned=combined.tolist(),pooled=pooled,ms=round((time.monotonic()-started)*1000,1),
                       device=torch.cuda.get_device_name(),n_tokens=len(four[0][0]))
if __name__=='__main__':
    from contextlib import redirect_stdout
    p=argparse.ArgumentParser()
    p.add_argument('--sample',action='store_true')
    args=p.parse_args()
    if args.sample:
        reqs=json.load(open('data/external.json',encoding='utf8'))[:2]
    else:
        request=json.load(sys.stdin)
        reqs=request if isinstance(request,list) else [request]
    if len(reqs)>40:raise ValueError('一次最多 40 题')
    with redirect_stdout(sys.stderr):
        out=list(run(reqs))
    print(json.dumps(out,ensure_ascii=False))
