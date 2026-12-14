"""Generate the numerical annex, without choosing any model by test accuracy."""
from analyze import *
def build():
    summary=read(ROOT/'summary.json')
    ds=summary['datasets']
    states=read(ROOT/'diagnostics.json')
    order=['test','fresh','national','mtr','ceval']
    labels=['中文 LogiQA','新增逻辑题','国考','MTR 原样本','C-Eval 子集']
    output=['# 逐组数值附录','[实验结论](README.md) · [模型设计](architecture.md) · [复核说明](reproduce.md)',
       '实验使用种子 42、43、44。准确率单位为 %，净差和区间单位为百分点。斜线分隔的整数按种子顺序给出。开发集用于选择模型和退出规则，未将路由器拟合分数列为外测。']
    def table(header,rows):
        body=['| '+' | '.join(map(str,r))+' |' for r in [header,['---']+['---:']*(len(header)-1),*rows]]
        output.append('\n'.join(body))
    methods={'full':'上轮全参','one':'本轮独立单遍','d1':'阻尼模型 K=1','d2':'阻尼模型 K=2','d3':'阻尼模型 K=3','d4':'阻尼模型 K=4',
             'adaptive':'按题分配 K，成本 0.01','free':'按题分配 K，成本 0','v1_1':'独立答案头，一步','v1_4':'独立答案头，四步',
             'res_1':'残差修正，一步','res_4':'残差修正，四步','pc_1':'PC，一步','pc_4.1':'PC 四步模型的第一步',
             'pc_4.2':'PC 四步模型的第二步','pc_4.3':'PC 四步模型的第三步','pc_4':'PC，四步','zero':'PC 反馈关闭','rotate':'PC 反馈错位','exit':'PC 允许零步退出',
             'belief_1':'选项反馈，一步','belief_4.1':'选项反馈四步模型的第一步','belief_4':'选项反馈，四步','open':'选项反馈固定初始概率','latest':'选项反馈只看最新槽'}
    output.append('## 全部外测')
    table(['配置']+[f"{l}（{ds[k]['n']}）" for l,k in zip(labels,order)],
        [[label]+[f"{ds[k]['metrics'][m]['pct']:.2f}" for k in order] for m,label in methods.items()])
    def counts(x):return ' / '.join(str(t) for t in x)
    def interval(ci):return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
    pairs={'d4-one':'阻尼四步 − 独立单遍','d4-d1':'阻尼四步 − 同权重单步','d4-full':'阻尼四步 − 上轮全参','d1-one':'阻尼单步 − 独立单遍',
        'adaptive-d1':'按题选 K − 同权重单步','adaptive-one':'按题选 K − 独立单遍','v1_4-v1_1':'独立答案头四步 − 一步',
        'res_4-res_1':'残差四步 − 一步','pc_4-pc_1':'PC 四步 − 独立一步','pc_4-pc_4.1':'PC 四步 − 自身首步','pc_4-full':'PC 四步 − 上轮全参',
        'pc_4-res_4':'PC 四步 − 残差四步','pc_4-zero':'PC 四步 − 关闭反馈','pc_4-rotate':'PC 四步 − 误差错位','exit-full':'PC 退出 − 上轮全参',
        'belief_4-belief_1':'选项反馈四步 − 一步','belief_4-belief_4.1':'选项反馈四步 − 自身首步','belief_4-open':'选项反馈 − 固定初始概率',
        'belief_4-latest':'选项反馈 − 只用最新槽','belief_4-full':'选项反馈四步 − 上轮全参'}
    for k,label in zip(order,labels):
        data=ds[k];r=data['metrics']
        output.append(f"## {label} · {data['n']} 道 · {data['stems']} 组题干")
        table(['配置','答对题数','平均准确率','NLL','Brier'],[[title,counts(r[key]['counts']),f"{r[key]['pct']:.2f}",f"{r[key]['nll']:.3f}",f"{r[key]['brier']:.3f}"] for key,title in methods.items() if key in ['full','one','d1','d4','adaptive','res_4','pc_1','pc_4','exit','belief_1','belief_4']])
        rows=[]
        for key,title in pairs.items():
            a=data['paired'][key]
            rows.append([title,f"{a['pp']:+.2f}",interval(a['ci95']),counts(a['fixed']),counts(a['spoiled'])])
        table(['同题比较','净差','95% 区间','改对','改错'],rows)
        if k=='test':
            for key in ('d4-one','pc_4-pc_1'):
                output.append(f"{pairs[key]}的双侧 97.5% 区间为 {interval(data['paired'][key]['ci975'])}。")
        table(['控制方式','平均计算步数','各种子停在 0、1、2、3、4 步的题数'],
            [[methods[m],f"{q['mean']:.3f}",' / '.join(', '.join(map(str,c)) for c in q['counts'])] for m,q in data['steps'].items()])
        output.append('事后读取正确答案再选出口会大幅高估线上结果。此处只用它衡量增加计算可能挽回多少题。')
        table(['模块','首步到四步准确率','四次间曾改选的比例','至少一次选对的比例'],
                [[t,' / '.join(f'{x:.2f}' for x in states[k][m]['accuracy']),f"{states[k][m]['any_changed']:.2f}",f"{states[k][m]['ever_correct']:.2f}"] for m,t in [('inner','阻尼'),('v1','独立答案头'),('res','残差'),('pc','PC'),('belief','选项反馈')]])
    output.append('## 开发集干预与单种子补充')
    table(['开发集','准确率','NLL','Brier'],[[title,f"{ds['dev']['metrics'][k]['pct']:.2f}",f"{ds['dev']['metrics'][k]['nll']:.3f}",f"{ds['dev']['metrics'][k]['brier']:.3f}"] for k,title in [('one','独立单遍'),('untrained','独立单遍直接运行四步阻尼'),('d1','循环权重单步'),('d4','循环权重四步'),('undamped','循环权重四步去阻尼')]])
    table(['种子 42 补充','上轮全参','同原训练集 PC 一步','同原训练集 PC 四步','另加数据 PC 一步','另加数据 PC 四步'],
        [[label,f"{ds[k]['metrics']['full']['seed_pct'][0]:.2f}"]+[f"{ds[k]['seed42_only'][name]['pct']:.2f}" for name in ('train-pc1','train-pc4')]+[f"{ds[k]['metrics'][name]['seed_pct'][0]:.2f}" for name in ('pc_1','pc_4')] for k,label in zip(order,labels)])
    output.append('## 训练资源')
    output.append('时长仅统计每周期训练循环，不含权重加载、缓存、验证与保存。外挂均复用已冻结的上轮底座，表中只含新增训练。峰值为 PyTorch 已分配的最大 GiB。')
    table(['配置','更新参数','开发集选中周期','累计秒','峰值 GiB'],[[k,f"{v['params']:,}",v['epoch'],f"{v['sec']:.2f}",f"{v['peak']:.2f}"] for k,v in summary['training'].items()])
    (ROOT/'tables.md').write_bytes(('\n\n'.join(output)+'\n').encode())
if __name__=='__main__':build()
