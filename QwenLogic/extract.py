"""Read full original Chinese stems/questions/choices, no symbolic annotation at any stage."""
from pathlib import Path
import argparse,os,hashlib, time, re,json, torch, random
import corpus
from transformers import AutoTokenizer,AutoModelForCausalLM
ROOT=Path(__file__).resolve().parent
STORE=ROOT/'cache'
STORE.mkdir(exist_ok=True)
STAGES=(12,18,22,25,28)
INSTR='请仔细阅读以下逻辑推理题，从四个选项中选择最符合题意的一项。只回答正确选项的大写字母（A、B、C 或 D），不要解释。\n\n'
def data():
    tr,d,t=corpus.load()
    ext=json.loads((ROOT/'data/external.json').read_text(encoding='utf8'))
    assert not (set(map(corpus.key,tr+d+t))&set(map(corpus.key,ext)))
    sets=dict(train=tr,dev=d,test=t,exam=ext)
    if (ROOT/'data/extra.json').exists():
        ex=json.loads((ROOT/'data/extra.json').read_text(encoding='utf8'))
        assert not (set(map(corpus.key,tr+d+t))&set(map(corpus.key,ex)))
        sets['extra']=ex
    return sets

def prompt(row,tok,order):
    def strip(s,i):
        c='ABCD'[i]
        s=s.strip()
        return re.sub('^'+c+r'\s*[.．、:：)）]\s*','',s,flags=re.I)
    lead,tail=tok.apply_chat_template([dict(role='user',content='[REPLACE]')],tokenize=False,
        add_generation_prompt=True,enable_thinking=False).split('[REPLACE]')
    s=lead+INSTR+row['text'].strip()
    pos=[len(s)]
    s+='\n'+row['question'].strip()
    pos.append(len(s))
    for j,k in enumerate(order):
        s+='\n'+'ABCD'[j]+'. '+strip(row['options'][k],k)
        pos.append(len(s))
    s+=tail
    return s,pos

def prepare(rows,tok,order=(0,1,2,3)):
    strings,pos=zip(*(prompt(r,tok,order) for r in rows))
    enc=tok(list(strings),add_special_tokens=False,return_offsets_mapping=True,padding=False,truncation=False)
    import bisect
    result=[]
    for ids,offsets,bounds in zip(enc['input_ids'],enc['offset_mapping'],pos):
        ends=[end for _,end in offsets]
        out=[bisect.bisect_left(ends,p) for p in bounds]+[len(ids)-1]
        assert max(out)<len(ids) and out==sorted(out)
        result.append((ids,out))
    return result

def base():
    tok=AutoTokenizer.from_pretrained(str(ROOT/'model'),local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(str(ROOT/'model'),local_files_only=True,dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    assert [tok.encode(s,add_special_tokens=False) for s in 'ABCD']==[[32],[33],[34],[35]]
    print('Qwen3',sum(p.numel() for p in lm.parameters()),torch.cuda.get_device_properties(0),flush=True)
    return tok,lm

@torch.no_grad()
def extract(lm,inputs,token_budget=9000,stash=None):
    ordered=sorted(range(len(inputs)),key=lambda i:len(inputs[i][0]))
    batches=[];g=[]
    for i in ordered:
        if g and (len(g)+1)*len(inputs[i][0])>token_budget:batches.append(g);g=[]
        g.append(i)
    batches.append(g)
    snapshots=[]; logits=[]; offsets=[]; tokens=0
    if stash:stash.mkdir(exist_ok=True,parents=True)
    for j,ix in enumerate(batches):
        L=max(len(inputs[k][0]) for k in ix)
        ids=torch.tensor([inputs[k][0]+[0]*(L-len(inputs[k][0])) for k in ix],device='cuda')
        p=torch.tensor([inputs[k][1] for k in ix],device='cuda')
        ar=torch.arange(len(ix),device='cuda')[:,None]
        # Causal attention: right padding cannot affect earlier, selected token positions.
        h=lm.model(input_ids=ids,use_cache=False,output_hidden_states=True).hidden_states
        assert len(h)==29
        last=h[-1][ar[:,0],p[:,-1]]
        z=last.float()@lm.lm_head.weight[32:36].float().T
        feats=torch.stack([h[k][ar,p] for k in STAGES],dim=1)
        snapshots.append(feats.cpu());logits.append(z.cpu())
        if stash:
            n=[len(inputs[k][0]) for k in ix]
            mask=torch.arange(L,device='cuda')[None,:]<=p[:,-1,None]
            tokens+=sum(n)
            offsets.append(dict(ix=ix,lengths=n))
            torch.save(h[25][mask].cpu().contiguous(),stash/f'{j:04d}.pt')
        del h,feats
        if j%80==0 and len(batches)>20:print('batch',j,len(batches),flush=True)
    if stash:(stash/'index.json').write_text(json.dumps(offsets))
    inv=torch.argsort(torch.tensor(ordered))
    return torch.cat(snapshots)[inv],torch.cat(logits)[inv]

def save(kind,part,lm,tok,order,budget,cache_tokens):
    t=time.time()
    ip=prepare(part,tok,order)
    print('begin',kind,len(ip),sum(len(x[0]) for x in ip),max(len(x[0]) for x in ip),flush=True)
    xs,z=extract(lm,ip,budget,STORE/(kind+'-states') if cache_tokens else None)
    assert torch.isfinite(xs).all() and torch.isfinite(z).all()
    torch.save(dict(x=xs,z=z,order=list(order),ids=[r['example_id'] for r in part],
                    y=torch.tensor([order.index(r['answer']) for r in part])),STORE/(kind+'.pt'))
    print('saved',kind,xs.shape,'seconds',round(time.time()-t,2),'peak',round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
    if kind=='dev':print('dev raw',float(z.argmax(1).eq(torch.tensor([r['answer'] for r in part])).float().mean()),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sets',nargs='+',default=['dev','exam','test','train'])
    p.add_argument('--budget',type=int,default=9500)
    p.add_argument('--cache-tokens',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(4)
    sets=data()
    tok,lm=base()
    print('prompt suffix',repr(prompt(sets['dev'][0],tok,[0,1,2,3])[0][-48:]),flush=True)
    for key in a.sets:
        raw,*o=key.split('_')
        order=tuple(int(ch) for ch in o[0]) if o else (0,1,2,3)
        save(key,sets[raw],lm,tok,order,a.budget,a.cache_tokens)
if __name__=='__main__':main()
