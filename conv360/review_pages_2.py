from review_pages import *
def group2():
 service=read('service_summary')
 g=service[service.family=='gnb']
 loss=one(service.query("family=='iid30' and cap==128 and n==24"))
 header('有限载荷下，预付改变了什么？','通信成本　/　一次确认与因果预付',
 r'每档终端数和确认载荷测试 15 组 5G 记录的 23 个请求时点。对扩展规模重新计算每版预算。新位图必须在确认时发送，旧历史才可预付。满载荷仍放不下新位图的情形单列。')
 assert g.requests.nunique()==1
 panel('R11-Feasibility',f'每格 {whole(g.requests.iloc[0])} 个请求。左图为不预付的超限次数，右图为在线编号的最大累计预付量',
  f'96 台的新位图占 120 字节，超过 64 和 96 字节的载荷上限。所有配置共 {whole(g.requests.sum()-g.valid.sum())} 次不可行，允许预付时有 {whole(g.valid.sum())} 次能在一次确认内恢复，不预付时为 {whole(g.no_prepay.sum())} 次。')
 panel('R12-Loss','独立丢包下确认峰值与 24 版本总账，24 台、128 字节',
  rf'每档使用六组模拟轨迹和 23 个请求时点。预付将旧历史字节移至更早的回执。丢包率为 30\% 时，按需同步减去逐版上报原始位图的平均总字节差为 {loss.full_B-loss.reference_full_B:+.2f}。')
 d=[]
 for n,v in g.groupby('n'):
  d.append([n,whole(v.requests.sum()-v.valid.sum()),whole(v.valid.sum()),whole(v.no_prepay.sum()),whole(v.dp_equal.sum()),whole(v.max_paid.max()),whole(v.dp_max.max())])
 grid('已知群体回执时，恢复完整历史所需的公开定宽预付量',
      ['终端','不可行','可行','零预付可行','与最优相等','预付峰值（B）','最大差距（B）'],d)
 note(r'动态规划逐版枚举允许的公开宽度，按累计预付量保留最小的最坏剩余集合规模。这里比较完整历史恢复的代价，不将其等同于仅复现判定的最低代价。扩大终端数采用已有记录的子集或拼接，未新增实测链路。')

 q=read('cell_ledger_summary').set_index('measure')['mean']
 req=read('service_all').query("family=='gnb' and cap==128 and n==24")
 fidelity=read('fidelity')
 r=one(fidelity[(fidelity.panel=='balanced')&(fidelity.model=='q15')&(fidelity.method==FTC)])
 header('额外反馈承担什么功能，又能省下多少字节？','通信成本　/　交付总账与实际输出',
  rf'30\,ms 蜂窝记录中，第 12 版后请求切换。不反馈的原增益与 FedTwinCast 每版平均用 {prec(q.down/24)} 和 {prec(q.full/24)} 字节。FedTwinCast 相对原增益的变化率为 {100*(q.full/q.down-1):+.2f}\%，相对逐版上报原始位图的节省率为 {100*(1-q.full/q.full_sync):+.3f}\%。')
 panel('R17-Billing','请求时点不同，累计节省与确认峰值如何变化',
  f'左图在固定 24 版窗口内统计，正值表示节省。右图扣除固定开销。24 台、128 字节的 5G 记录共 {whole(len(req))} 次请求，不预付时有 {whole(req.no_pre.gt(req.cap).sum())} 次超限。无预付和允许预付的确认峰值分别为 {whole(req.no_pre.max())} 和 {whole(req.ack_payload.max())} 字节。')
 panel('R18-Fidelity','与完整目标预测相符的请求净增数及实际答对的请求净增数',
  rf'固定第 24 版、30\,ms 的终端分片。1.5B 上，联合检验使 {whole(r.moved_to)} 次预测转为与完整目标一致，{whole(r.moved_from)} 次转为不一致。对真实标签，纠正 {whole(r.fix)} 次，新增错误 {whole(r.broken)} 次。')
 assert np.isclose(q.full,q.down+q.receivers+q.fixed+q.payload)
 d=[['原增益',whole(q.down),0,0,0,0,0,whole(q.down)],
    ['逐版位图',whole(q.down),whole(q.receivers),whole(q.fixed),0,0,whole(q.full_sync-q.down-q.receivers-q.fixed),whole(q.full_sync)],
    ['FedTwinCast',whole(q.down),whole(q.receivers),whole(q.fixed),prec(q.group),prec(q.remainder+q.prepayment),whole(q.new_bitmaps),prec(q.full)]]
 grid('同一 24 版窗口内的平均字节，第 12 版后请求，六条蜂窝记录',
      ['方案','下行','终端反馈','固定开销','群体回执','历史编号','新位图','合计'],d,8.8)
 note(r'纳入本协议定义的反馈、预付、切换确认及后续位图。固定目标回放不含训练上传，切换请求未规定线长，单列其代价边界。未计链路层开销，协议未触发补传。反馈提供广播前判定能力，不能保证分类收益。')

 header('一次确认恢复状态需要多久？','执行成本　/　确认处理和连续版本',
 r'区分两个时间窗口。局部恢复实验在同一主机的两个进程间发送确认数据。连续回放再计入无线记录中的接收时限、末个终端反馈到达及中心生成下一版报文的时间。')
 panel('R13-Loop','128 字节载荷上限下，局部确认恢复耗时',
  '每个条件重复三次取中位数。以同一输入和位图输出比较原算术实现及多精度整数库实现。包括本机回环、提取编号及恢复位图，不含真实回程网络。')
 panel('R14-Cycle',r'24 台，30\,ms 下行接收窗口，按 1 秒发版间隔比较',
 r'每种模型 108 条序列。第一版判定要重建此前状态，后续只递推一版。每个样本取前版 30\,ms 加最慢上行记录，再加本机确认编解码、状态维护、原报文生成、检验和封装。右图覆盖第 15 至 24 版。')
 z=read('cycle_model').set_index(['model','phase']);d=[]
 for q,a in zip(X,sizes):
  for p,name in [('switch','首次'),('later','后续')]:
   r=z.loc[q,p];d.append([a,name,whole(r.n),prec(r.cycle_ms_mean),prec(r.cycle_ms_p50),prec(r.cycle_ms_p95),prec(r.max_cycle),whole(r.miss)])
 grid('单核顺序回放，毫秒。达到或超过 1 秒计作超时',
      ['模型','阶段','事件','均值','中位数','P95','最大值','超时'],d)
 first=z.xs('switch',level='phase');later=z.xs('later',level='phase')
 note(f'首次 {whole(first.n.sum())} 个事件有 {whole(first.miss.sum())} 次超时，后续 {whole(later.n.sum())} 个事件有 {whole(later.miss.sum())} 次超时。时间由无线记录和服务器实测处理组合而成。未计入新目标训练、手机侧推理和边缘至中心的真实回程。')

 header('切换后，哪些计算可以并行？','执行成本　/　配对调度复测',
 r'中心从确认恢复历史后，可用既有报文重建状态，同时为已知的新目标生成原增益报文。两项完成后再重放、拟合并检验。两个线程都不读取待发版本的真实收包结果。')
 panel('R19-Components','单核顺序回放中，每个阶段的平均耗时与整体 P95',
  '堆叠段依次为记录中的无线时间与本地确认处理、缓存状态恢复、原增益报文生成、联合检验及其余计算。后者含投影重放、拟合及封装。分项均值用于区分首次处理和后续递推的主要开销。')
 panel('R20-Overlap','切换后的同一输入分别运行两种调度，交替安排运行先后',
  '每一对均固定目标、历史、候选生成规则和掩码集合，并核对输出报文字节。对角线下方表示并行更快。并发批次在同机训练期间计时。若另有训练退出后的批次，则反转先后次序。两批与上页首次运行分开计数。')
 d=[];paired=[];p2=(TABLE/'review/isolated_result.csv').exists()
 for typ,file in [('并发','overlap')]+([('训练后','isolated')]if p2 else []):
  z=read(file+'_result').set_index('model')
  paired.append(f'{typ}时，双核有 {whole(z.faster.sum())} 对加快，消除 {whole(z.recovered.sum())} 次超时，新增 {whole(z.lost.sum())} 次。')
  for q,a in zip(X,sizes):
   r=z.loc[q]; d.append([typ,a,prec(r.serial_p95),prec(r.overlap_p95),prec(r.median_difference),whole(r.miss_serial),whole(r.miss_overlap),whole(r.lost)])
 grid('每行 108 对，毫秒。节省为同一事件单核减双核的中位数',
      ['负载','模型','单核 P95','双核 P95','配对节省','单核超时','双核超时','新增超时'],d,8.9)
 note(''.join(paired)+'跨批次的负载、测试先后与时段均有变化，不能单独估计负载效应。')

 header('终端数和每版包数分别增加时，瓶颈在哪里？','系统规模　/　状态存储与枚举',
 r'固定一条 5G 记录，在两种模型的 MASSIVE 上用同一训练种子，取第 14、22、24 版。固定至 Xeon Platinum 8470Q 的一个逻辑核。每个配置预热两次再测 20 次。该压力测试单独测量中心的处理阶段。')
 panel('R15-Processing','固定十包，改变终端数量',
  '从原报文生成后开始，计入状态维护、投影重放、拟合、联合检验和封装。分批实现每次至多处理八行历史，并与参考实现核对候选判定及报文字节。右图为进程驻留内存峰值，含解释器和工作区。重建与逐版递推共用同一参考进程。')
 panel('R16-Masks','固定一个候选，枚举不同长度的试验掩码',
  '以第 22 版的 41 条记录构造计算负载。十包使用原分包，其余仅为重新分包后的算术测试。固定终端数比较不同包数的单候选枚举耗时。右图只计一块工作数组，不能视作整个进程的内存。')
 z=read('scale_pooled').query("phase=='steady'").set_index(['n','variant']);d=[]
 for n in [12,24,48,96]:
  r=z.loc[n,'base'];u=z.loc[n,'tile']
  d.append([n,whole(r.cache),whole(r.history_B),prec(r['median']),prec(u['median']),prec(r.test_share),prec(r.rss_max),prec(u.rss_max)])
 grid('逐版递推。耗时取中位数（ms），缓存与内存峰值为 MiB，位图为平均字节',
      ['终端','状态缓存','位图','参考','分批',r'检验占比（\%）','参考峰值','分批峰值'],d,8.8)
 note(f"96 台的参考实现和分批实现，中心处理耗时中位数分别为 {prec(z.loc[(96,'base'),'median'])} 和 {prec(z.loc[(96,'tile'),'median'])} 毫秒。位图按有效位紧密存放，缓存按每台两个双精度矩阵计，均为逻辑存储量。未测量真实移动设备的推理时延或能耗。")


 header('额外控制消息和回程时间会改变哪些结论？','系统边界　/　按既有记录推算',
 r'剩余字节数和剩余时间是两种不同的余量。下图分别改变单次切换的额外字节和每一版的额外耗时。横轴是敏感性分析的条件，未将未定义的请求长度或未测的网络时延写入实测结果。')
 panel('R39-Switch','相对每版传回逐台位图，仍有净节省的记录占比',
  '固定 24 版和 128 字节确认载荷。仅给按需协议加收一次切换费用，等额时不算节省。下表分别给出平均节省和每条记录都节省时可增加的字节上限。')
 panel('R40-Delay','在一秒周期内串行处理，前一次未完成的工作推入下一次',
  '固定各版本的记录时延和处理时间。每版增加同一时长，再加前版超出一秒的部分。比较首次与后续周期的超时比例，检查积压对下一周期的影响。')
 u=read('control_thresholds').query("request=='12'");d=[]
 for label,channel in [('5G，8 ms','gnb'),('蜂窝，20 ms','cell20'),('蜂窝，25 ms','cell25'),('蜂窝，30 ms','cell30'),('蜂窝，40 ms','cell40'),('蜂窝，50 ms','cell50')]:
  r=one(u[u.family==channel])
  d.append([label,whole(r.n),prec(r.mean_gain_B),whole(r.minimum_gain_B),whole(r.maximum_gain_B),whole(r.latest_mean_strict_B),whole(r.latest_all_strict_B)])
 grid('第 12 版后请求。先列节省量，再列保持严格节省可额外承受的整字节数。两者都按完整窗口计算',
     ['场景','记录数','均值','最小','最大','平均仍省','逐条均省'],d,8.8)
 note(r'累计成本不反映单版能否容纳请求。这里仅研究单次控制消息计入总量的影响，不假设它可以占用已经分配给位图的确认载荷。两条时间曲线也没有把外加耗时解释为真实设备的推理时间。')
