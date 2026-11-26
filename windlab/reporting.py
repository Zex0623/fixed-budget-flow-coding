"""Source-backed result tables. A synthetic demo is never labelled real data."""
from . import runtime
from html import escape
from pathlib import Path
from statistics import mean
from collections import defaultdict
import math


def _table(headers,rows):
    return '<div class="table"><table><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'


def report_suite(root,results,config):
    root=Path(root)
    groups=defaultdict(list)
    for r in results:
        groups[(r['method'],r['latent_dim'])].append(r)
    rows=[]
    for (method,rank),items in groups.items():
        rows.append([method,rank,','.join(str(r['seed']) for r in items),
            f'{mean(r["global_rmse"] for r in items):.6f}',f'{mean(r["roi_rmse"] for r in items):.6f}',
            f'{mean(r["mean_wire_bytes"] for r in items):.0f}',f'{mean(r["mean_compute_ms"] for r in items):.2f}',
            items[0]['decoder_tensor_bytes'],items[0]['compute_backend']])
    selection=runtime.read_json(root/'selected_on_validation.json')
    source=results[0]['source_kind']
    planning=[]
    for r in results:
        episodes=runtime.read_json(root/r['run_dir']/'planning_records.json')
        queries=[q for e in episodes if e.get('applicable') for q in e.get('rows',[])]
        if queries:
            planning.append({'run':r['run_dir'],'queries':len(queries),
                'mean_regret':mean(q['true_penalized_regret'] for q in queries),
                'violations':sum(q['true_violation'] for q in queries),
                'oracle_infeasible':sum(q['oracle_infeasible'] for q in queries),
                'agreement':sum(q['reference_agreement'] for q in queries),
                'raw_file':r['run_dir']+'/planning_records.json'})
    source_note={'synthetic':'这些是合成傅里叶场上的本地流程验证。',
                 'measurement':'这些结果来自公开实测 PIV 的时序留出片段。'
                 }.get(source,'这些结果来自公开三维 LES 数值风场。同一 LES 的时间窗口互相关联。')
    body=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>WindLab V3 results</title><style>body{{font:16px/1.7 system-ui,"Microsoft YaHei";max-width:1300px;margin:24px auto;padding:20px;color:#193140}}h1,h2{{color:#215b77}}.note{{padding:16px;background:#fff2db}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px;border-bottom:1px solid #ccd9df;white-space:nowrap;text-align:left}}th{{background:#edf4f8}}</style><h1>WindLab V3：严格码量下的风场预测</h1><p class="note">{source_note}</p>
<p>选择规则在读取测试结果前执行：相同验证目标与预定码量预算下，对每个方法/秩平均各训练种子的验证分数；导出最小预定种子，不能挑测试赢家或最佳测试种子。</p><p><strong>验证集选定：{escape(selection['method'])}，秩 {selection['latent_dim']}，代表种子 {selection['representative_seed']}。</strong>选中简单方法时也保留原结果，不能为了新网络主张改变选择规则。</p>
{_table(['方法','每帧潜变量','种子','全域RMSE','ROI RMSE','实际B/预测','本地计算ms','预装解码张量B','计算后端'],rows)}
<p>RMSE使用数据清单中的物理速度单位。表中是各种子RMSE的算术均值，完整逐种子值见suite_metrics.json。POD等方法发送32B头和H×r个float32码，稀疏方法发送同长的H×r对uint16位置与binary16值。Persistence发送最后一整帧并重复，码量单列。静态解码张量、归一化和网格信息与动态消息分别计量。</p>
<p>神经模型可在CUDA运行，线性模型在CPU运行，表中明确后端；不把两者时间当作同设备算子性能比较。计时含本地编码、序列化、解码及设备传输，不含真实网络、上游风场采集或规划。</p>
<h2>规划次指标</h2><p>只在SI单位及适用大小的二维/三维体积上生成两机有限候选查询，评价同一真实未来网格下的代价和违规。它不是实机闭环、全局轨迹优化或安全证明。全部候选数组与未适用原因在每个run的planning_records.json中保留。</p>
{_table(['运行','查询数','均值regret','真值违规数','真值无可行候选数','与真值选择一致数','完整记录'],[[p['run'],p['queries'],f"{p['mean_regret']:.6f}",p['violations'],p['oracle_infeasible'],p['agreement'],p['raw_file']] for p in planning])}
<h2>下一步</h2><p>先核对 source_kind、时间切分、模型消融与ROI-POD强基线，再解释结果。无压力/外力/边界信息时，物理项仅为三维（或真实二维）散度正则，不能写成已满足Navier–Stokes全部方程。将3D切片错误地约束为二维无散度会被程序拒绝。</p><p>本报告无全局首创或发表保证。重新调参后应使用新的最终确认集，不反复在相同测试块上筛选。</p></html>'''
    (root/'report.html').write_text(body,encoding='utf-8')
