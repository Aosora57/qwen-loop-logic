"""Generate a self-contained classroom lab. Scores come from fixed recorded logits."""
from analysis_run import *
def build():
    parts,models,cfg=load_all(42)
    lab=dict(cases=parts['national'],config=cfg,groups={})
    for label in ('test','national','ceval','mtr','mtr_logic','mtr_math','mtr_semantic'):
        q=parts[label];body=dict(n=len(q),gold=''.join('ABCD'[x['answer']] for x in q),model={})
        for method,v in models.items():
            record=v[label]
            pred=record['logits'].argmax(-1)
            a=dict(pred=[''.join('ABCD'[t] for t in row) for row in pred])
            if 'linear1_p' in record:
                for name in ['linear','pc']:a[name]=record[name+'1_p'].tolist()
            body['model'][method]=a
        lab['groups'][label]=body
    html=(ROOT/'page.template.html').read_text(encoding='utf8')
    (ROOT/'dashboard.html').write_text(html.replace('__PACK__',json.dumps(lab,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
if __name__=='__main__':build()
