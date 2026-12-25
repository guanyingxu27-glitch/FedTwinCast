from review_pages import *
def group3():
 h=read('head_effects').query("regime=='fixed'")
 header('换用同一分类头，哪些变化仍可归于交付？','贡献归属　/　同一步长的配对对照',
 r'两种分类头分别与六种外部方法、完整右因子、FedTwinCast、FTC-R4、FTC-R4+ 交叉。固定每种方法自己的基准步长，四个内部配置均取 0.004。各配置每个种子训练 360 轮，匹配训练分区、批次和参与终端。')
 panel('R21-Readout','多视图头减常规头，百分比准确率之差以百分点计',
  f'每个面板内两种模型共用横轴。{len(h)} 个配对均值中有 {whole(h.acc.gt(0).sum())} 个为正，范围为 {prec(h.acc.min())} 至 {prec(h.acc.max())} 个百分点。换头同时改变训练时的得分与梯度，含分块权重重估，不能将差值解释为单独更换末轮分类器的效果。')
 panel('R22-FixedSteps','每一步均沿用前一配置的其他部分，横线为条件于当前划分的配对区间',
 r'从左至右依次为 FedTwinCast 减完整右因子、FTC-R4 减 FedTwinCast、FTC-R4+ 减 FTC-R4。第一步以十包全收替代完整下发，第二步加入秩四上传，第三步改变中心更新。')
 d=[]
 for r in read('head_overall').query('regime=="fixed"').set_index('axis').loc[['delivery','uplink','server']].itertuples():
  def rfmt(k):return signed(getattr(r,k))+' ['+signed(getattr(r,k+'_lo'))+', '+signed(getattr(r,k+'_hi'))+']'
  d.append([dict(delivery='十包下发',uplink='秩四上传',server='中心调节')[r.Index]]+[rfmt(u)for u in ['single','multi','interaction']])
 grid('先对每个种子的六组任务等权平均，再按种子配对重抽。交互为两种分类头下效应之差（多视图减常规）',
      ['增量处理','常规头','多视图头','交互'],d)
 note('表中在固定中心步长下比较相邻配置。正文中的三因素消融另以 FTC-R4+ 的步长为条件，且每次固定另两项开启，比较对象不同。')

 delivery=read('delivery_totals')
 delivery=delivery[(delivery.method==FTC)&(delivery.reference=='right')]
 assert len(delivery)==6 and not delivery.duplicated(['model','task']).any()
 includes=delivery.acc_lo.le(0)&delivery.acc_hi.ge(0)
 header('交叉熵与准确率怎样随步长和下发方式变化？','训练动态　/　早期回落与长期性能',
  '在 3B 的 MASSIVE 任务上，用相同分类头和三档步长分别运行完整右因子和十包全收对照，检查早期波动是否只出现在采用接收缓存的配置。')
 panel('R23-Early','多视图头，前 60 轮各测试检查点的六种子均值',
  '虚线和实线分别给出完整右因子与 FedTwinCast，符号表示步长。早期回落按每个种子的最低准确率是否低于其初始值判定。下表列出各步长的回落次数，避免均值曲线掩盖种子间的差异。')
 panel('R24-Delivery','相对完整右因子的末轮差值，多视图头，越接近零表示相应指标越接近',
  '圆点为各自按验证集选参的结果，横线是六种子配对百分位区间。菱形固定步长 0.004。准确率与宏 F1 用百分点表示。交叉熵按 FedTwinCast 减完整右因子计算，正值表示损失增大。')
 d=[]
 e=read('early_rate_seeds').query('head=="multi"')
 for (m,r),z in e.groupby(['method','rate']):
  assert len(z)==6
  d.append([name_of(m),f'{r:.3f}',f'{int(z.below0.sum())}/6',prec(z.drop60.mean()),prec(z.acc.mean()),f'{z.ce.mean():.3f}'])
 grid('3B、MASSIVE。每个种子的初始准确率减去含初始点的前 60 轮最低值，再取均值',
      ['下发','步长','曾回落','平均回落（百分点）',r'末轮准确率（\%）','末轮交叉熵'],d)
 note(f'按验证集各自选参，六组末轮准确率均值差的绝对值最大为 {delivery.acc.abs().max():.3f} 个百分点，{whole(includes.sum())} 组逐项区间包含零。测试交叉熵差的点估计有 {whole(delivery.ce.gt(0).sum())} 组为正。未预设等效界值，不能据此宣布等效。')
 if (F/'R25-Grid.pdf').exists() and (F/'R26-Sensitivity.pdf').exists():gridpage()
 if (F/'R41-Confirmation.pdf').exists()and (F/'R42-Peer.pdf').exists():confirmpage()
 if (F/'R45-ThreeMetrics.pdf').exists()and (F/'R46-SeedPairs.pdf').exists():jointpage()
 header('同一条训练轨迹，通信量增加时任务指标如何变化？','通信效率　/　可靠下行下的逐轮轨迹',
 r'每条线连接 66 个记录点，横轴为累计通信量的对数刻度。每点横纵坐标均对六个种子求均值。首点计初始化，后续计至相应轮次终止时的实际协议字节。各方法均使用多视图头，步长取原稿 360 轮验证配置。')
 panel('R27-AccuracyBytes','测试准确率与累计通信量',
  '按相同轮次比较累计字节差，可以区分十包下行与秩四上传的影响。图中保留全部观测值，检查早期准确率是否回落及其对应的通信代价。')
 panel('R28-F1Bytes','宏 F1 与累计通信量',
 r'同色蓝线以点型和线型区分。每个点先计算本次预测在各有支持类别上的 F1，再按类别平均。曲线与上图使用完全相同的预测矩阵、版本号和通信记录。')
 note(r'两图固定总轮数，不能沿曲线插值冒充按预算重训的分数。按预算决定训练时长和选参的结果另列。MB 按 $10^6$ 字节计，账本没有模拟未发生的重传。')

 header('首次达标的字节与完整训练的字节是两种成本','通信效率　/　首次越线与全程账本',
 r'按任务固定 80\%、95\%、90\% 三条描述性水平线，观察现有记录中首次达到该准确率的检查点。初始即达标的运行只计初始化，未达到的运行保留未达标标记。该统计没有用于选参或提前停止。')
 panel('R29-Targets','六个种子均达到时给出字节中位数及最小至最大范围',
  '灰区圆、方旁的数字表示六个种子中达到水平线的个数。初始检查点也参与判断。首次越线不表示后续持续达标。')
 panel('R30-Total','每组先按种子平均，再对六组任务等权平均。各列为对数刻度',
  '横线从 1 MB 起画。将完整右因子与十包交付配对，比较下行和总字节的变化。FTC-R4 与 FTC-R4+ 进一步改变上传格式。各项均按完整训练窗口累计。')
 v=read('locked_targets').query("target=='absolute' and task=='massive'").set_index(['method','model'])
 d=[]
 for m in ['rot','right',FTC,'low','shaped']:
  w=[name_of(m)]
  for q in X:
   z=v.loc[m,q]
   assert 0<=z.reached<=z.n==6
   w.extend([f'{z.t_reached:g}',prec(z.all_reached_B/1e6)] if z.reached==z.n else ['---','---'])
  d.append(w)
 grid(r'MASSIVE 首次达到 80\% 的中位数。中位轮次可能位于相邻两个观测轮次之间',
      ['方法','1.5B 轮次','1.5B MB','3B 轮次','3B MB'],d)
 note('仅在六个种子全部达标时报告轮次和字节的中位数，未全部达标以破折号表示。轮次和字节分别取中位数，比较时需同时考虑每轮代价和达到水平线所需的轮数。')
 if (F/'R31-Time.pdf').exists()and (F/'R32-Resources.pdf').exists():clockpage()
 if (F/'R33-Rounds.pdf').exists()and (F/'R34-FixedBudget.pdf').exists():budgetpage()
 if (F/'R35-NoFeedback.pdf').exists() and (F/'R36-Flips.pdf').exists():noackpage()
 if (F/'R37-Receivers.pdf').exists() and (F/'R38-Links.pdf').exists():clientpage()


def budgetpage():
 v=read('cap_envelope');p=read('cap_ledger');data=[]
 header('相同字节预算允许的训练轮数相差多少？','通信效率　/　外部对照与贡献分解',
  f'每组用 FTC-R4+ 完成 360 轮的字节数设上限，随模型及任务在 {prec(p.cap.min()/1e6)} 至 {prec(p.cap.max()/1e6)} MB 之间。六种外部方法各用三种传输精度，均配多视图头。计入初始化、上行、下行与反馈，允许训练到预算可负担的最后一整轮。')
 panel('R33-Rounds','各配置可完成的轮次。区间给出跨任务、模型及两批种子的范围',
  f'三列中仅外部方法改变传输精度。最后四行采用各自的固定格式作参照，前三个内部对照只在首批种子运行。全部配置中最多可完成 {whole(p.max_round.max())} 轮。限制字节并未限制训练时间。')
 panel('R34-FixedBudget','FTC-R4+ 减去各指标最强的外部结果，交叉熵取反向差，正值有利',
 r'每个任务、模型和指标分别在 18 个外部配置中取最优均值。横线给出按六个种子配对重抽并重新取最优值的 95\% 逐项区间。两批种子不等于两套独立的语料或信道。')
 for a,b in [('initial','right'),('initial',FTC),('initial','low'),('initial','shaped'),('replicate','shaped')]:
  q=p[(p.cohort==a)&(p.method==b)];assert len(q)==6
  lo,hi=q.min_round.min(),q.max_round.max()
  rounds=whole(lo) if lo==hi else whole(lo)+'--'+whole(hi)
  y=v[(v.cohort==a)&(v.method==b)].groupby('metric').change.mean()
  data.append([name_of(b)+(' 复验'if a=='replicate'else ''),rounds,prec(q.total.mean()/1e6),signed(y.acc),signed(y.f1),signed(y.ce)])
 grid(r'各配置对外部最优均值的差，再对六组等权平均。准确率与宏 F1 用百分点表示',
     ['配置','轮次','已用 MB','准确率差','宏 F1 差','交叉熵降幅'],data)
 acc=p[p.cohort=='initial'].groupby('method').acc.mean()
 note(f'首批六组任务中，FTC-R4 减 FedTwinCast 的平均准确率差为 {signed(acc["low"]-acc[FTC])} 个百分点，FTC-R4+ 减 FTC-R4 为 {signed(acc["shaped"]-acc["low"])} 个百分点。若训练轮数不同，差值同时包含训练机会变化的影响。')

def seed_score(panel,method):
 d=read('seed_counts')
 x=d[(d.panel==panel)&(d['head']=='multi')&(d.method==method)]
 assert len(x)==6 and (x.hi+x['eq']+x.lo).sum()==36
 return '/'.join(str(int(x[k].sum()))for k in ['hi','eq','lo'])
def gridpage():
 header('给各方法相同的调参次数后，差距还在吗？','交叉消融　/　等额选参与搜索范围',
 r'每种更新法和分类头使用同一批数据、相同的六个种子与 360 轮。取各方法基准步长的 1、1/2、2 倍，再以 1/4、4、1/8、8 倍扩展。七档包含原三档。两种范围分别锁定步长，并在六种外部方法中选择验证准确率最高者。')
 v=read('grid_boundary')
 cnt=v.groupby('grid').boundary.sum()
 assert len(v)==40 and cnt[7]<=120 and cnt[3]<=120
 panel('R25-Grid','七档搜索。每个点与同一分类头、同一搜索范围的对照配对',
 r'按末五次验证的总命中数选择步长和外部对照。测试集仅用于报告。FTC-R4+ 在两种读出下都使用训练端预条件器。常规头不调用多视图分类器。区间给出给定验证选择后按六个训练种子配对重抽的结果。')
 panel('R26-Sensitivity','固定多视图分类头，改变所有方法可选的步长数',
  f'用对称扩展的七档搜索检查三档选择对边界的敏感性。全部 120 个配置中，三档和七档各有 {whole(cnt[3])}、{whole(cnt[7])} 个选到边界。复用相同预测，不把扩展算成独立复验。')
 t=read('grid_summary');d=[];a=read('grid_changes').query("grid==7")
 for m in ['right',FTC,'low','shaped']:
  z=t[(t.method==m)&(t.grid==7)].set_index('head')
  d.append([name_of(m)]+[s for typ in ['single','multi']for s in [signed(z.loc[typ,'validation_gap']),signed(z.loc[typ,'gap']),str(int(z.loc[typ,'gap_wins']))+'/6']]+[seed_score('wider',m)])
 grid('七档下六组平均准确率差（百分点）。验证列固定验证优胜者，最强列取最高测试均值，胜组按后者计',
      ['配置','常规·验证','常规·最强','胜组','多视图·验证','多视图·最强','胜组','逐次胜/平/负'],d,8.8)
 note(f'允许各自选参后，换头带来的点估计在 60 组中有 {whole(a.positive.sum())} 组为正。等额选参只控制候选数。末列按多视图头下各次训练的六个外部对照最高分比较，36 次共享六组种子。')


def clockpage():
 header('少传字节能否缩短完成训练所需的时间？','执行成本　/　单卡串行实测',
 r'单张 RTX PRO 6000 上依次运行十种配置。每种配置覆盖两种模型、三项任务和六个种子。顺序在模型和任务内打乱，复测沿用原来的多视图头和步长，逐轮核对参与记录、中心参数、字节账单及测试检查点的预测。')
 panel('R31-Time','测试准确率与实测累计时间。横轴按一加秒数的对数布点',
 r'每条轨迹给出从初始化至第 360 轮的 66 个检查点，按同轮六个种子取均值。包含本次运行的准备和评价。预先提取特征与装入共享输入的耗时未计入。训练、编解码与评价同机运行，没有加上通信链路时延。')
 panel('R32-Resources','完成 360 轮的分项时间与峰值分配量。点为中位数，横线为最小至最大值',
 r'每种模型和方法合计 18 次运行。左图累计逐轮训练及交付，轮前轮后同步 GPU。中图另含初始化和各检查点评价。右图按运行取 PyTorch 已分配显存峰值，包含常驻张量，不含驱动与其他进程占用。')
 u=read('elapsed_curves').loc[lambda frame:frame['round'].eq(360)];assert len(u)==360
 d=[]
 for m in ['fedsb','right',FTC,'low','shaped']:
  row=[name_of(m)]
  for q in X:
   a=u[(u.model==q)&(u.method==m)]
   assert len(a)==18
   row.extend([prec(a.fit_s.median()),prec(a.elapsed_s.median()),prec(a.peak_B.median()/2**30)])
  d.append(row)
 grid('两种模型上的中位时间（秒）和分配峰值（GiB），均按相同的 18 次运行统计',
      ['配置','1.5B 轮内','总计','峰值','3B 轮内','总计','峰值'],d,8.8)
 z=read('rate_crossover_summary').set_index('model').loc[X]
 assert len(z)==2 and z.n.eq(18).all()
 note(r'仅作敏感性推算。若上下行等速、串行传输且无额外等待，以 Full B 为参照，每对用节省的总比特除以增加的总秒数。1.5B、3B 的持平速率中位数分别为 '+prec(z.median_Mbps.iloc[0])+'、'+prec(z.median_Mbps.iloc[1])+r'\,Mbit/s。低于各自临界值才可抵消计算代价。此处固定 360 轮，未实测网络时延。')

def noackpage():
 gaps=read('noack_parameters')
 end=gaps[gaps.t==360]
 check=read('noack_audit')
 assert len(end)==len(check)>0
 third=read('noack_thirds').query("method=='all'").set_index('third')
 header('在可靠下行上，省去反馈能否换来更多训练？','贡献归属　/　固定上传方式和优化器',
  rf'同一多视图头、同一锁定步长和全收序列下，独立编码原增益报文，取消全部接收反馈。逐轮比较 24 台终端的持久缓存及组号。{whole(len(end))} 次训练在第 360 轮的工作副本参数误差相对降幅中位数为 {end.relative_pct.median():.3f}\%。')
 panel('R35-NoFeedback','启用反馈和工作副本后的准确率差，横线为逐项配对区间',
  rf'第 360 轮，各次训练累计字节差（有反馈减无反馈）平均为 {prec((check.wire-check.nominal).mean())} 字节。同预算取消反馈后，最多可增加 {whole(check.more.max())} 轮。额外轮次延续参与和采样序列，按初始步长的 2\% 训练，没有重选步长。')
 panel('R36-Flips','相同轮数和输入下，原增益到工作副本造成的累计正确性变化',
  f"三种配置合计，首段和末段分别含 {whole(third.loc[1,'n'])} 和 {whole(third.loc[3,'n'])} 个请求实例。改变预测的请求分别有 {whole(third.loc[1,'flips'])} 和 {whole(third.loc[3,'flips'])} 个，图中只计正误互换。每段跨度为 120 轮，只统计启用后的测试点。")
 u=read('noack_overall');d=[]
 for m in [FTC,'low','shaped']:
  for part in ['rounds','cap']:
   t=one(u[(u.method==m)&(u.rule==part)])
   d.append([name_of(m),'轮数'if part=='rounds'else '字节',signed(t.diff_acc),
             '['+signed(t.diff_acc_lo)+', '+signed(t.diff_acc_hi)+']',signed(t.diff_f1),f'{t.diff_ce*1e6:+.3f}',whole(t.fix),whole(t.loss)])
 grid('末次比较。准确率及宏 F1 取六组等权平均差（百分点）。最后两列按测试请求计数',
      ['配置','固定','准确率','95\\% 区间','宏 F1',r'交叉熵 $\times 10^6$','纠正','新增'],d,8.8)
 note(r'全收使各台状态一致，每个测试点按完整测试集计一次，重复请求不代表独立用户。等轮数比较隔离工作副本的影响，等预算比较还包括额外训练机会。区间按六个种子配对重抽，未校正多重比较。')

def clientpage():
 header('终端解码需要多久，换一组链路后结论是否改变？','部署边界　/　单终端解码与跨链路比较',
  '训练进程退出后，在服务器绑定一个逻辑核，按第 24 版实际按时到达的报文逐台计时。对每个输入和实现预热一次，随机交错重复三次，取中位数。按实收到包数分组比较。')
 s=read('receiver_summary');d=[]
 assert len(s)==12 and np.isfinite(s[['peak_cache','peak_work']]).all().all()
 t=read('receiver_pairs');assert len(t)>0 and t.counts.between(0,10).all()
 panel('R37-Receivers','相同到包集合下三种解码规则的单终端计算代价',
  f'计时从解析报文到生成缓存及工作副本。上两行采用参考实现，下两行复用一次解析的中间量。逐项对照原批量结果，最大绝对差为 {max(s.peak_cache.max(),s.peak_work.max()):.2e}。不含网络、公共逆变换和任务推理。服务器计时不等于移动设备时延。')
 panel('R38-Links','相对端侧投影的准确率下降率差。正值表示 FedTwinCast 下降更频繁',
 r'固定测试分片和训练种子。蜂窝 30\,ms 与 5G 8\,ms 各有 6、15 条记录。左图含所有交付，右图只计两种方案均降低参数误差的交付。蓝线由配对种子均值重抽得到，绿线给出每次剔除一条记录后的范围。')
 u=read('channel_response')
 for kind,q in [('cell','q15'),('cell','q30'),('gnb','q15'),('gnb','q30')]:
  tok=u[(u.channel==kind)&(u.model==q)]
  a=one(tok[tok.scope=='all']);b=one(tok[tok.scope=='both'])
  d.append([('蜂窝'if kind=='cell'else '5G')+' '+sizes[X.index(q)],whole(a.n),whole(a.ftc_down),whole(a.local_down),signed(a.delta),whole(b.n),signed(b.delta)])
 grid('同一次交付相对原增益的准确率下降数及下降率差（百分点）。右两列限于同时改善参数的子集',
      ['记录','全部','本文下降','端侧下降','率差','交集','交集率差'],d,9.0)
 note('逐条剔除可以检查单条记录的影响，但不能消除两组在设备、窗口和信道条件上的差异。交集受两种算法事后选择影响，不能据此估计采用某一算法的因果效应。')

def confirmpage():
 header('固定原验证集选择后，新训练种子能复现差距吗？','交叉消融　/　独立训练种子',
 r'七档搜索在原六种子上为每种更新方法和分类头分别确定步长，并在六种外部方法中确定验证优胜者。更换初始化、终端参与顺序与批内抽样，固定请求划分和训练轮数。两种分类头、十种方法、六个模型与任务组合各复验六次，共 720 次。')
 u=one(read('repeat_primary'))
 panel('R41-Confirmation','预先指定的比较。每个种子先在六组任务上等权平均，最后配对比较两个差值',
 r'左图为 FTC-R4+ 与同头验证优胜者的准确率差。右图用多视图头的差值减去常规头的差值。圆、方、菱形的均值附六种子配对重抽区间。两种分类头可有不同的步长和对照，因此该量包括选参及对照变化。')
 panel('R42-Peer','多视图头，复验组相对两种基线选择的准确率差',
 r'实心点固定原验证优胜者。空心点改与新六种子中测试均值最高的外部方法比较，按种子配对重抽时重选该方法。两者均使用原验证锁定的步长，未以新种子调整训练。横线为逐项 95\% 区间。')
 v=read('repeat_comparisons');z=read('repeat_effects');assert len(z)==60
 data=[]
 for m in ['right',FTC,'low','shaped']:
  r=v[(v.method==m)&(v.metric=='acc')]
  assert len(r)==12
  data.append([name_of(m)]+[y for hd in ['single','multi'] for w in [r[r['head']==hd]] for y in (signed(w.validation_gap.mean()),signed(w.gap.mean()),str(int((w.gap>1e-10).sum()))+'/6')]+[seed_score('repeat',m)])
 grid('六组平均准确率差（百分点）。验证与最强分别对应实心、空心点，胜组按后者计算',
      ['配置','常规·验证','常规·最强','胜组','多视图·验证','多视图·最强','胜组','逐次胜/平/负'],data,8.85)
 note('两差之差的均值为 '+signed(u.interaction)+' 个百分点，正、负、平各 '+str(int(u.ahead))+'、'+str(int(u.behind))+'、'+str(int(u.tied))+
 r' 次。若种子独立且非零差值正负等可能，双侧符号检验 $p='+f'{u.sign_p:.5f}'+r'$。复用原测试集。末列在多视图头下按同一种子的六基线最高分比较，36 次共享六组种子。')

def jointpage():
 header('准确率、宏 F1 与损失能否在同一次训练中同时改善？','交叉消融　/　逐种子三指标复核',
 r'沿用七档选参结果与两批 360 轮训练。对每个模型和任务，按指标分别取六种外部方法中准确率最高、宏 F1 最高和交叉熵最低的值。上图比较六种子均值，下图要求在同一训练种子上同时胜出。')
 p=read('joint_intervals')
 a=p[(p['head']=='multi')&(p.method=='shaped')&(p.panel=='repeat')]
 v=a.groupby('metric').gap.mean()
 assert len(a)==18 and not a.duplicated(['metric','model','task']).any()
 assert set(v.index)=={'acc','ce','f1'} and a.groupby('metric').size().eq(6).all()
 cross=a[(a.metric=='acc')&a.lo.le(0)&a.hi.ge(0)]
 panel('R45-ThreeMetrics','多视图头下 FTC-R4+ 相对外部对照的差值，正值有利',
  rf'误差线为逐项 95\% 配对种子重抽区间，每次重选对照。新种子下准确率与宏 F1 平均差为 {signed(v.acc)}、{signed(v.f1)} 个百分点，交叉熵平均降幅为 {v.ce:+.4f}。六组中有 {whole(len(cross))} 组的准确率区间含零。')
 panel('R46-SeedPairs','每个位置对应相同模型、任务与训练种子的比较，均用多视图头',
 r'每行左右各六格，分别按 62001 至 62006、62301 至 62306 排列。圆圈表示三项指标均严格胜过全部六种外部方法。实心圆还须在三项上都胜过完整右因子。短横表示至少一项持平或落后。')
 j=read('joint_seed')
 assert len(j)==576 and j.jointB.le(j.joint).all()
 data=[]
 for k,n in [('wider','首批'),('repeat','复验')]:
  for met in [FTC,'low','shaped']:
   z=j[(j.panel==k)&(j.method==met)]
   p=z[z['head']=='multi'];r=z[z['head']=='single']
   assert len(p)==len(r)==36
   data.append([n,name_of(met)]+[whole(p[g].gt(1.e-10).sum())for g in ['accuracy','macro','loss']]+[whole(p.joint.sum()),whole(p.jointB.sum()),whole(r.joint.sum())])
 grid('每行 36 次配对。单项与三项均要求严格领先。末列给出常规头下对六种外部方法的结果',
      ['批次','配置','准确率','宏 F1','损失','三项','三项含 Full B','常规头三项'],data,8.95)
 note('这是对既有预测的事后分解。各任务复用同一批种子，同一任务复用测试请求。36 次比较不能当作 36 份独立样本，也不涉及同字节预算下的性能。')
