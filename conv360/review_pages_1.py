from review_pages import *
def group1():
 totals=read('exact_totals').set_index('method').loc[FTC]
 sources=read('exact_sources')
 assert totals.tested==sources.candidates.sum()
 rejected=totals.correct_reject+totals.false_pass
 accepted=totals.correct_pass+totals.false_reject
 assert accepted+rejected==totals.tested
 z=read('opportunity_fraction').set_index('method')
 assert z.n.nunique()==1
 single=z.loc['singleton']
 header('联合检验与独立穷举的结论是否一致？','判定依据　/　参考程序与配对收益',
  f'两种模型、三项任务、六个种子和 15 组 5G 记录共给出 {whole(totals.tested)} 个候选。独立程序从报文字节正序恢复缓存，在固定双精度输入下用整数运算复算误差增量，最后与原判定配对。')
 panel('R01-Independent','与独立参考判定不一致的比例',
  f'参考程序拒绝 {whole(rejected)} 项，通过 {whole(accepted)} 项。联合检验误接受 {whole(totals.false_pass)} 项，误拒绝 {whole(totals.false_reject)} 项。浅色三行分别用零预测、上一版位图和组内均值替代逐台预测。')
 panel('R02-Overlap','相同终端、相同版本上同时改善的次数和幅度',
  f'左图按改善次数计算重合率。逐包检验的 {whole(single.helped)} 次改善中，{whole(single.both)} 次也出现在联合检验中。右图以原误差为分母计算相对降幅，将两法较小降幅的总和除以对照总降幅。')
 d=[]
 for k in ['mean','full','singleton',FTC]:
  r=z.loc[k]
  d.append([name_of(k),whole(r.helped),whole(r.hurt),whole(r.both),f'{r.peak_harm:.6f}',f'{r.common_mass_pct:.3f}'])
 grid(f'{whole(single.n)} 个交付终端版次中的参数误差变化',
      ['规则','下降','增加','共同下降',r'最大增幅（\%）',r'重合降幅（\%）'],d)
 note(f'核验覆盖 {whole(sources.member_cases.sum())} 个候选与组员的组合，共 {whole(sources.mask_checks.sum())} 次逻辑掩码检验。重复输入可共用结果。整数比较仅对给定的浮点操作数精确，不能据此推断分类正确率。')

 endpoints=read('joint_endpoints')
 z=endpoints.query("panel=='balanced'").set_index(['model','method'])
 assert z.n.nunique()==1
 header('实际收到的适配器怎样改变终端分类表现？','任务收益　/　同一批测试请求',
  rf'取 CellReplay 六条记录，截止时间为 30\,ms。对两种模型、三项任务和六个种子，取第 24 版配对比较。24 台终端各用一个互不重叠的测试分片。每个模型共 {whole(z.n.iloc[0])} 次终端交付。')
 panel('R03-Endpoints','参数误差增加、准确率下降与最大跌幅',
  '判定准确率下降时不设容忍区间。'+''.join(f'{size} 的 FedTwinCast 参数误差下降 {whole(r.param_down)} 次、上升 {whole(r.param_up)} 次，准确率上升 {whole(r.more)} 次、下降 {whole(r.less)} 次。' for size,r in zip(sizes,z.xs(FTC,level='method').loc[X].itertuples())))
 panel('R04-Tail','与原增益相比，均值、最差一台和末位一成的准确率差',
 r'每条记录内先按各方法的准确率分别排序。末位一成取最差两台和第三台的 40\%，总权重为 2.4 台。再对种子、任务和记录等权平均。图中横线为按训练种子配对重抽样的 95\% 区间，横轴单位为百分点。')
 d=[]
 for q,a in zip(X,sizes):
  for m in ['baseline',loc,'singleton',FTC]:
   r=z.loc[q,m]
   d.append([a,name_of(m)]+[f'{v:.3f}'for v in [r.client_acc,r.min_acc,r.tail_acc,r.mean_client_f1,r.task_degradation,r.peak_drop]])
 grid('终端等权统计，百分数。末列为全部配对中最大的下降百分点',
      ['模型','方法','均值','最差','末位一成','宏 F1','下降率','最大跌幅'],d,8.95)
 note('每台的宏 F1 只对该台测试集有真实样本的类别取平均。终端等权与按请求汇总采用不同的权重。这里的终端是接收轨迹和测试分片的组合，同一请求在不同记录中重复出现。')

 header('测试请求怎样分配，会改变下降率的解释吗？','任务收益　/　终端样本分配',
 r'保留每台的接收历史、实收位图、参数解码和模型输出，仅重新分配被评分的测试请求。若整台终端命中数减少一次即算下降，分片大小本身就会改变这一指标。')
 panel('R05-Sampling','三种测试样本分配下，准确率严格下降的终端比例',
 r'原分片将打乱后的请求近似均分。公共测试集把同一任务的全部测试请求交给每台评分。标签偏斜按类别用浓度 0.35 的狄利克雷分布合成。三个横轴量程不同。公共测试集为诊断条件，不代表真实用户分布。')
 panel('R06-Paired','FedTwinCast 的下降率减去各对照的下降率',
  '横轴单位为百分点。负值表示联合检验出现下降的频次更低。以训练种子为抽样单位，保留每个种子下各任务和链路之间的配对。')
 z=endpoints[endpoints.method==FTC].set_index(['model','panel'])
 assert z.n.nunique()==1
 d=[]
 for q,a in zip(X,sizes):
  for p,lab in [('balanced','原分片'),('common','公共'),('skew','标签偏斜')]:
   r=z.loc[q,p]
   d.append([a,lab,whole(r.less),whole(r.less05),whole(r.less1),f'{r.peak_drop:.3f}',f'{r.delta_tail:+.4f}'])
 grid(f'每行 {whole(z.n.iloc[0])} 次交付。按不同容忍值统计准确率下降次数',
      ['模型','分配',r'$>0$',r'$>0.5$ 点',r'$>1$ 点','最大跌幅','末位一成变化'],d)
 note('末两列单位为百分点。公共测试集的准确率分辨率更细。比较同一模型下各阈值的计数，可以区分微小下降和较大下降。')

 if (F/'R43-Deadline.pdf').exists()and (F/'R44-WindowGap.pdf').exists():windows()
 z=read('support').query("panel=='common' and method=='local_projection'").set_index(['model','overlap'])
 margin=read('margin_pooled')
 margin=margin[margin.method==FTC].set_index(['model','band'])
 header('工作副本的改变范围与下降频次有何关系？','贡献归属　/　覆盖范围与决策边界',
  '在公共测试集上，以实际右因子的逐字节摘要识别工作副本是否发生改变。先比较全部交付事件，再单列两种方法都改变右因子的事件。')
 panel('R07-Coverage','公共测试集上的准确率下降率',
  '每个模型都采用相同的原增益参照。下表给出全部交付和共同改变子集中的配对计数。两种方法的下降率均以所在行的事件数为分母。')
 panel('R08-Margin','回到原测试分片，按请求统计从对到错与从错到对',
  ''.join(f"{size} 的 {whole(margin.loc[(q,'all'),'changed'])} 次标签改变中，{whole(margin.loc[(q,'low'),'changed'])} 次落在原前两名得分差最小的一成内。" for q,size in zip(X,sizes))+'图中不计错误类别之间的变动。')
 d=[]
 for q,a in zip(X,sizes):
  for t,lab in [('all','全部'),('both','两者都改')]:
   r=z.loc[q,t]
   d.append([a,lab,whole(r.cases),whole(r.fewer_ftc),whole(r.fewer_ref),f'{r.conditional_diff:+.3f}',f'[{r.ci_low:+.3f}, {r.ci_high:+.3f}]'])
 grid('配对下降次数和频率差，差值为 FedTwinCast 减端侧投影',
      ['模型','事件','总数','本文','端侧投影','差值（点）',r'95\% 区间'],d)
 note(r'两者都改变的子集由方法执行后的结果确定，不能识别因果效应。若原始第一、二名的得分差大于各类得分改变量的极差，则最大得分类别不变。该条件只用于离线解释。')

 z=read('life_total').set_index('arm')
 base=z.loc['original']
 header('跨版参数保护能否推出持续的准确率保护？','连续运行　/　按终端轨迹配对',
  f'每种配置用 15 组 5G 记录分别续训 360 轮。常规头有 {whole(base.n)} 条终端轨迹。同一轨迹内，各规则使用相同目标。第 14 轮起逐轮比较参数误差，在保存的检查点比较准确率。')
 panel('R09-Trajectories','常规分类头下的累计覆盖率与逐次变化',
  f'左图统计整条轨迹，右图按检查点统计。参数误差下降 {whole(base.all_better)} 次、上升 {whole(base.all_worse)} 次。共 {whole(base.tested)} 个终端测试点，准确率上升 {whole(base.accuracy_better)} 次、下降 {whole(base.accuracy_worse)} 次。')
 panel('R10-Signs','按一条轨迹内曾出现的准确率变化方向分组',
  f'四类互斥。常规头下 {whole(base.accuracy_ever_down)} 条轨迹至少有一次下降，其中 {whole(base.ever_both)} 条也有过上升。只统计第 15、18、21、24 轮及其后每六轮的记录，不对中间轮次插值。')
 d=[]
 for m,l in zip(arms,['常规头','多视图头','FTC-R4','FTC-R4+']):
  r=z.loc[m];d.append([l]+[whole(r[k])for k in ['params_ever','accuracy_ever_up','accuracy_ever_down','ever_both','ever_down1','always_unchanged']])
 grid('每种配置按自身原增益配对。除首项参数指标外均为准确率事件',
      ['配置','参数曾改善','曾上升','曾下降','两者均有',r'曾降 $>1$ 点','始终不变'],d)
 note(rf'首列按至少一次参数误差下降统计，常规头为 {whole(base.params_ever)} 条，占 {prec(100*base.params_ever/base.n)}\%。同一训练种子与多个链路条件配对。重复检查点不代表独立重复。')

def windows():
 a=read('window_summary');e=read('window_exposure')
 z=read('window_mix')
 yes=z[z.scope=='both'];local=z[z.scope=='local']
 diff=z.groupby(['model','deadline'])['diff'].sum()
 assert not z.duplicated(['model','deadline','scope']).any()
 assert len(a)==60 and a.n.nunique()==1
 assert diff.index.equals(a.groupby(['model','deadline']).size().index)
 assert z.groupby(['model','deadline']).cases.sum().eq(a.n.iloc[0]).all()
 assert (z['diff']==z.dn_ftc-z.dn_local).all()
 header('同一批链路上改变截止时间，下降率如何变化？','任务收益　/　无线时限与可用机会',
  rf'各档采用相同六条蜂窝记录、三项任务与六个种子。各自用历史段重新估计先验，再按同一组测试时点重建缓存。每档每个模型有 {whole(a.n.iloc[0])} 次配对，含全失。20 和 50\,ms 为敏感性分析。')
 panel('R43-Deadline','先按各自时限与原增益配对，再统计终端数。两侧纵轴量程不同',
  f'左侧计参数误差严格减小，右侧计准确率严格下降。{len(diff)} 组中，联合检验的准确率下降次数少于端侧投影的有 {int((diff<0).sum())} 组。各档合计，两法分别下降 {whole(z.dn_ftc.sum())}、{whole(z.dn_local.sum())} 次，上升 {whole(z.up_ftc.sum())}、{whole(z.up_local.sum())} 次。')
 panel('R44-WindowGap',r'FedTwinCast 减端侧投影。误差线为六种子配对重抽的逐项 95\% 区间',
 r'为区分两种模型，各点在相同时限上左右微移。第一项负值表示较少终端下降，后两项正值表示分数较高。各方法按准确率独立排序取末位一成。时限同时影响先验、实收位图和后续预测。')
 d=[]
 for ms in (20,25,30,40,50):
  v=e[e.deadline==ms];assert len(v)==6
  u=a[a.deadline==ms].set_index(['model','method'])
  d.append([ms,prec(v.late24.mean()),prec(v.wire.mean()/24)]+
    [whole(u.loc[(m,h),'less']) for m in X for h in [FTC,loc]]+
    [whole(u.loc[(m,FTC),'param_down'])for m in X])
 grid(r'第 24 版漏收率（\%）与准确率下降次数。字节为头 24 版包含反馈的每版均值，末两列为本文参数改善次数',
      ['ms','漏收','字节','1.5B 本文','端侧','3B 本文','端侧','1.5B 改善','3B 改善'],d,9)
 note(f'两法均改善参数的 {whole(yes.cases.sum())} 次交付中，准确率下降次数分别为 {whole(yes.dn_ftc.sum())}、{whole(yes.dn_local.sum())}。另有 {whole(local.cases.sum())} 次仅端侧投影改善参数，其中准确率下降 {whole(local.dn_local.sum())} 次、上升 {whole(local.up_local.sum())} 次。各档共用请求与链路，不能据此估计因果效应。')
