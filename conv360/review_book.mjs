// Review workbook. Run with the same @oai/artifact-tool build as book.mjs.
import {Workbook,SpreadsheetFile,FileBlob} from '@oai/artifact-tool'
import {readFile,writeFile,mkdir,access} from 'node:fs/promises'
import path from 'node:path'
import {strict as A} from 'node:assert'
const [Z,mode]=process.argv.slice(2)
const work=path.join(Z,'qc','ReviewBook'),draft=mode==='preview',out=draft?work:path.join(Z,'outputs','review20261222')
A(draft||mode==='final')
await mkdir(work,{recursive:true})
await mkdir(out,{recursive:true})
const RT=path.join(Z,'tables','review')
const cache={}
async function rows(src){
 if(cache[src])return cache[src]
 const q=(await readFile(path.join(RT,src+'.csv'),'utf8')).replace(/^\uFEFF/,'')
 const csv=await Workbook.fromCSV(q,{sheetName:'Raw'})
 const [tags,...a]=csv.worksheets.getItemAt(0).getUsedRange(true).values
 A.equal(new Set(tags).size,tags.length,src)
 const cv=x=>x===null||x===''?null:typeof x==='number'?x:Number.isFinite(Number(x))?Number(x):x
 cache[src]=a.filter(r=>r[0]!=null&&r[0]!=='').map(r=>Object.fromEntries(tags.map((v,i)=>[v,cv(r[i])])))
 return cache[src]
}
const one=(arr,fn)=>{const z=arr.filter(fn);A.equal(z.length,1);return z[0]}
const has=async n=>{try{await access(path.join(RT,n+'.csv'));return true}catch{return false}}
const methods={baseline:'原增益',mean:'组均值',full:'全收',singleton:'逐包',fedtwincast:'FedTwinCast',local_projection:'端侧投影',svd_rs:'低秩 + RS',mtdc_rs:'MTDC + RS',tq_mse:'TurboQuant',complete:'完整目标',ffa:'FFA-LoRA',flex:'FlexLoRA',rot:'FedRot-LoRA',fedex:'FedEx-LoRA',fedotab:'FedOTAB','fedsb':'Fed-SB',right:'Full B',low:'FTC-R4',shaped:'FTC-R4+',original:'常规头',shared:'多视图头'}
const mt=k=>{A(methods[k],k);return methods[k]},sz=v=>({q30:'3B',q15:'1.5B'})[v],task=v=>({massive:'MASSIVE',banking:'BANKING77',clinc:'CLINC150'})[v]
const plans=[]
function plan(name,title,cite,scope,cols,dat,flag=false){
 const spec=cols.split('|').map(z=>{const [title,w,f='s']=z.split('~');return {title,w:+w,f}})
 const n=spec.length
 A(dat.length>0)
 for(const r of dat){A(r.length===n,name);for(const v of r)A(v!=null&&(typeof v==='string'||Number.isFinite(v))&&v!=='',name+' '+String(v))}
 plans.push({name,title,cite,scope,spec,dat,flag})
}
const op=await rows('opportunity_total'),ext=await rows('exact_totals'),protect=op.map(({method:m,helped,hurt,both},i)=>{
 const x=one(ext,v=>v.method===m),k=i+8
 A.equal(x.correct_pass+x.false_reject+x.correct_reject+x.false_pass,x.tested)
 return [mt(m),x.tested,x.false_pass,x.false_reject,helped,hurt,both,
   '=IF(OR(COUNT(F'+k+',H'+k+')<>2,F'+k+'=0),"n.a.",H'+k+'/F'+k+')']
})
plan('逐台检验','独立穷举与实际交付的配对结果','exact_totals, opportunity_total','同次改善指该规则与联合检验在同一终端同一版本均有改善。覆盖率以各规则改善次数为分母。',
 '规则~149|候选总数~125~i|误通过~105~i|误拒绝~110~i|改善版次~104~i|受损版次~104~i|同次改善~102~i|覆盖率~100~pct',protect)
const j=await rows('joint_endpoints')
const paired=j.filter(d=>d.panel==='balanced')
A.equal(paired.length,20)
const p=paired.map((d,i)=>{let k=i+8
 A(d.n===2592&&d.deadline===30&&d.version===24)
 return [sz(d.model),mt(d.method),d.n,d.param_down,d.param_up,d.more,d.less,
 '=IF(OR(COUNT(D'+k+',H'+k+')<>2,D'+k+'=0),"n.a.",H'+k+'/D'+k+')',
 d.client_acc,d.min_acc,d.tail_acc,d.mean_client_f1,d.peak_drop,d.bytes??'n.a.']})
plan('终端表现','蜂窝回放第 24 版的逐台任务表现','joint_endpoints','30 ms。按终端等权，最差一台与最低一成先在每批内计算。损失均相对原增益。完整目标仅作参考。',
 '模型~68|方法~129|交付数~79~i|参数改善~95~i|参数受损~94~i|精度升~76~i|精度降~76~i|下降率~90~pct|均值 (%)~90~p|最差 (%)~90~p|最低一成 (%)~110~p|宏 F1 (%)~97~p|最大跌幅 (点)~117~p|每版 (B)~94~b',p)
const ll=await rows('life_total')
const life=['original','shared','low','shaped'].map((arm,i)=>{
 const v=one(ll,x=>x.arm===arm),k=i+8
 A(v.n===12960&&v.total_parameter===4497120&&v.tested===777600)
 return [mt(v.arm),v.n,v.all_better,v.all_worse,v.params_ever,v.accuracy_better,v.accuracy_worse,v.accuracy_ever_down,v.ever_both,
  '=IF(OR(COUNT(C'+k+',I'+k+')<>2,C'+k+'=0),"n.a.",I'+k+'/C'+k+')']
})
plan('连续运行','连续回放中的轨迹覆盖与任务变化','life_total','每配置 347 版共 4,497,120 个终端版次。任务统计限于 60 个检查点的 777,600 次观察，分母随指标变化。',
 '配置~140|轨迹~80~i|参数改善次~110~i|参数受损次~110~i|曾改善轨迹~111~i|精度升次~92~i|精度降次~92~i|曾降轨迹~92~i|有升有降~98~i|曾降比例~97~pct',life)
const fee=Object.fromEntries((await rows('cell_ledger_summary')).map(v=>[v.measure,v.mean]))
const ledger=[
 ['原增益',fee.down,0,0,0,0,0,0],['每版回传位图',fee.down,fee.receivers,fee.fixed,0,0,0,fee.full_sync-fee.down-fee.receivers-fee.fixed],
 ['FedTwinCast',fee.down,fee.receivers,fee.fixed,fee.group,fee.prepayment,fee.remainder,fee.new_bitmaps]]
for(let i=0;i<3;i++){
 let k=i+8,r=ledger[i]
 r.push('=IF(COUNT(F'+k+':I'+k+')<4,"n.a.",SUM(F'+k+':I'+k+'))',
        '=IF(COUNT(C'+k+':I'+k+')<7,"n.a.",SUM(C'+k+':I'+k+'))',
        '=IF(OR(COUNT(K'+k+',K$8)<2,K$8=0),"n.a.",K'+k+'/K$8-1)')
}
plan('通信成本','固定目标下的 24 版通信总量（字节）','cell_ledger_summary','蜂窝回放 30 ms，第 12 版后请求切换。按链路取均值。未计控制请求、训练上传和链路层开销。',
 '方式~155|下行~100~b|终端反馈~101~b|节点固定~95~b|群体回执~93~b|预付~81~b|编号尾部~88~b|新位图~86~b|净载荷~93~b|协议总量~110~b|较原增益~101~pct',ledger)
const ss=await rows('service_summary')
const ack=ss.filter(d=>d.family==='gnb').map((v,i)=>{
 const k=8+i
 return [v.n,v.cap,v.requests,v.valid,v.no_prepay,v.dp_equal,v.dp_feasible,v.max_paid??'n.a.',v.ack_peak_B??'n.a.',
  '=IF(OR(COUNT(E'+k+':F'+k+')<2,E'+k+'=0),"n.a.",F'+k+'/E'+k+')']
})
A.equal(ack.length,20)
plan('确认容量','预付对一次确认的影响','service_summary','5G 回放。每档含 15 组记录的 23 个请求时点。可行数排除了新位图本身放不下的请求。确认峰值含节点固定 40 B。',
 '终端数~85~i|净上限 (B)~102~i|请求数~89~i|可行数~88~i|无预付成功~115~i|等于最优~110~i|可完整恢复~121~i|最大预付 (B)~123~i|确认峰值 (B)~125~i|无预付成功率~129~pct',ack)
const time=await rows('scale_pooled')
plan('处理开销','单核中心的运行时间与内存','scale_pooled','两种模型各三版，每种配置预热后测 20 次。RSS 为进程驻留峰值，含工作区与解释器。缓存和位图为逻辑存储量。',
 '终端数~87~i|阶段~105|实现~91|次数~78~i|中位 (ms)~110~b|P95 (ms)~103~b|最慢 (ms)~108~b|检验占比 (%)~121~b|RSS (MiB)~110~b|缓存 (MiB)~105~i|位图 (B)~97~i',
 time.map(d=>[d.n,d.phase==='steady'?'递推':'重建',d.variant==='base'?'参考':'分批',d.runs,d.median,d.p95,d.worst,d.test_share,d.rss_max,d.cache,d.history_B]))

const base=await rows('head_effects')
const h0=base.filter(x=>x.regime==='fixed')
const haveGrid=(await has('wider_effects'))&&(await has('equal_effects'))
const havePair=await has('noack_cells'),haveTime=await has('elapsed_summary')
if(!draft)A(haveGrid&&havePair&&haveTime)
const headRows=[]
const listed=['ffa','flex','rot','fedex','fedotab','fedsb','right','fedtwincast','low','shaped']
const srcs=haveGrid?[h0,await rows('equal_effects'),await rows('wider_effects')]:[h0]
for(let i=0;i<srcs.length;i++){
 const v=srcs[i];A.equal(v.length,60)
 for(const t of ['massive','clinc','banking'])for(const q of ['q15','q30'])for(const k of listed){
  const r=one(v,v=>v.task===t&&v.model===q&&v.method===k)
  const line=headRows.length+8
  headRows.push([['固定','三档','七档'][i],task(t),sz(q),mt(k),i?r.single:r.single_acc,i?r.multi:r.multi_acc,
   '=IF(COUNT(F'+line+':G'+line+')=2,G'+line+'-F'+line+',"n.a.")',
   i?r.change_lo:r.acc_lo,i?r.change_hi:r.acc_hi])
 }
}
plan('分类头对照','常规与多视图分类头的配对差',haveGrid?'head_effects, equal_effects, wider_effects':'head_effects',
 '每行用六个训练种子配对。差值为多视图减常规。区间按种子重抽，条件为已选步长。固定档沿用基准步长，搜索档按验证集选步长。',
 '步长~82|任务~128|模型~74|方法~150|常规 (%)~99~p|多视图 (%)~108~p|差值 (点)~105~d|95% 下限~107~d|95% 上限~107~d',headRows,true)
const cap=await rows('cap_envelope')
const cc=cap.filter(v=>v.metric==='acc').map((v,i)=>{
 const r=8+i
 const id=v.peer.match(/^([a-z]+)(\d+)$/)
 return [v.cohort==='initial'?'首批':'复验',task(v.task),sz(v.model),mt(v.method),v.cap,mt(id[1]),Number(id[2]),v.baseline,v.trial,
 '=IF(COUNT(I'+r+':J'+r+')=2,J'+r+'-I'+r+',"n.a.")',v.lo,v.hi]
})
A(cc.length===30)
plan('同字节预算','总通信量受限时的末轮准确率','cap_envelope',
 '上限取 FTC-R4+ 的 360 轮用量。差值为配置减 18 项最优测试均值，每次重抽重新取最优。复验固定开发选择，未限制算力。',
 '批次~78|任务~125|模型~74|配置~132|上限 (B)~119~i|最强基线~128|位宽~66~i|基线 (%)~96~p|配置 (%)~96~p|差值 (点)~99~d|95% 下限~105~d|95% 上限~105~d',cc,true)
if(havePair){
 const g=await rows('noack_cells');A(g.length===36)
 plan('反馈对照','有反馈与关闭反馈的末轮对照','noack_cells',
  '前 360 轮逐版核验缓存。按字节上限对照时，无反馈的秩四上传配置可续训 12 轮，基础配置不能多训一整轮。百分点差为有减无。',
  '条件~87|模型~75|任务~125|配置~140|有反馈 (%)~104~p|无反馈 (%)~104~p|差值 (点)~107~d|95% 下限~105~d|95% 上限~105~d|F1 差 (点)~108~d|交叉熵差~119~exp',
  g.map((v,i)=>{let r=i+8;return [v.rule==='rounds'?'同轮':'同预算',sz(v.model),task(v.task),mt(v.method),v.acc,v.orig_acc,'=IF(COUNT(F'+r+':G'+r+')=2,F'+r+'-G'+r+',"n.a.")',v.diff_acc_lo,v.diff_acc_hi,v.diff_f1,v.diff_ce]}),true)
}
if(haveTime){
 const g=await rows('elapsed_summary');A(g.length===60)
 plan('训练计时','同一张 GPU 上串行复跑 360 轮','elapsed_summary',
  '六种子均值。总耗时含初始化与评估，排除预先冻结的特征抽取、文件归档和物理链路传播。单次峰值在种子间求均值。',
  '模型~80|任务~132|方法~149|轮内 (s)~101~b|合计 (s)~105~b|GPU (MiB)~112~b|RSS (MiB)~118~b|准确率 (%)~112~p|宏 F1 (%)~105~p|通信量 (B)~136~i',
  g.map(v=>[sz(v.model),task(v.task),mt(v.method),v.fit_s,v.elapsed_s,v.peak_B/(1024*1024),v.host_KiB/1024,v.accuracy,v.f1,v.total_B]),true)
}
const links=await rows('channel_response')
A.equal(links.length,8)
plan('链路对照','两组链路下的终端准确率下降率','channel_response',
 '下降相对原增益。交集仅含两种方法均降低参数误差的交付。率差为本文减端侧投影，区间按六个种子配对重抽。正值表示本文下降更频繁。',
 '模型~73|链路~113|子集~88|样本数~96~i|本文下降~101~i|端侧下降~104~i|率差 (点)~99~d|95% 下限~108~d|95% 上限~103~d|本文提升~91~i|端侧提升~96~i',
 links.map((v,i)=>{let r=i+8;A(Math.abs(100*(v.ftc_down-v.local_down)/v.n-v.delta)<1e-7)
  return [sz(v.model),v.channel==='cell'?'蜂窝 30 ms':'5G  8 ms',v.scope==='all'?'全部':'交集',v.n,v.ftc_down,v.local_down,
   '=IF(OR(COUNT(E'+r+':G'+r+')<>3,E'+r+'=0),"n.a.",100*(F'+r+'-G'+r+')/E'+r+')',v.ci_low,v.ci_high,v.ftc_up,v.local_up]}))
const fullRx=await has('receiver_summary')
A(draft||fullRx)
if(fullRx){
 const rx=await rows('receiver_summary');A.equal(rx.length,12)
 plan('终端计时','单个终端的报文解析和解码时间','receiver_summary',
  '蜂窝 30 ms，第 24 版。训练退出后绑定单个逻辑核，每次交付随机交错测三次取中位。不含推理与逆变换。未在手机上计时。',
  '模型~75|实现~110|解码方法~149|交付数~88~i|中位 (ms)~110~p|P95 (ms)~102~p|均值 (ms)~108~p|最大 (ms)~111~p|副本改变次数~112~i|精度降次~96~i',
  rx.map(v=>[sz(v.model),v.layout==='reference'?'参考实现':'复用解析',mt(v.method),v.n,v.median_ms,v.p95_ms,v.mean_ms,v.max_ms,v.modified,v.drops]))
}
const countsBySeed=(await has('seed_counts'))?await rows('seed_counts'):[]
A(draft||countsBySeed.length===144)
function countSix(panel,v) {
 if(!countsBySeed.length)return ['待核','待核']
 const z=one(countsBySeed,a=>a.panel===panel&&a.model===v.model&&a.task===v.task&&a.head===v.head&&a.method===v.method)
 A(z.hi+z.eq+z.lo===6&&z.hi_full<=z.hi)
 return [z.hi+' 胜 '+z.eq+' 平 '+z.lo+' 负',z.hi_full+' 次']
}
const compare=[]
for(const stage of ['equal','wider']){
 if(!await has(stage+'_contrasts'))continue
 const ss=await rows(stage+'_contrasts');A.equal(ss.length,48)
 for(const v of ss){
  let r=8+compare.length
  compare.push([stage==='equal'?'三档':'七档',sz(v.model),task(v.task),v.head==='single'?'常规':'多视图',mt(v.method),mt(v.validation_method),Math.abs(v.validation_gap)<1e-11?0:v.validation_gap,mt(v.ref),v.best,v.avg,
   '=IF(COUNT(J'+r+':K'+r+')=2,K'+r+'-J'+r+',"n.a.")',v.gap_lo,v.gap_hi,...countSix(stage,v)])
 }
}
A(draft||compare.length===96)
if(compare.length)plan('选参对照','同一分类头、同一搜索次数下与六种基线的准确率差','equal_contrasts, wider_contrasts, seed_counts',
 '验证对照按验证集选择。测试对照取六基线最高均值，重抽时重选。末两列逐个种子与六基线中的最高分比较，再计加入 Full B 后严格领先的次数，排除自身。',
 '范围~70|模型~74|任务~111|分类头~84|配置~119|验证对照~129|验证对照差~112~d|测试对照~129|对照 (%)~94~p|配置 (%)~94~p|测试对照差~112~d|95% 下限~103~d|95% 上限~103~d|逐种子对六基线~145|含 Full B 胜次~128',compare,true)
const haveRepeat=await has('repeat_comparisons')
A(draft||haveRepeat)
if(haveRepeat){
 const z=await rows('repeat_comparisons'),g=await rows('repeat_primary_seeds')
 A(z.length===144&&g.length===6)
 const listed=z.filter(x=>x.metric==='acc')
 plan('新种子复验','固定七档搜索结果后再训练的准确率','repeat_comparisons, seed_counts',
 '只换六个训练种子，划分、步长和验证优胜者固定。复验差值为配置减验证优胜者，区间按种子配对重抽。末两列按单个种子与六基线最高分比较，再计纳入 Full B 后的严格胜次，排除自身。',
 '模型~78|任务~120|分类头~92|配置~126|验证优胜者~125|对照 (%)~96~p|配置 (%)~96~p|复验差值 (点)~128~d|95% 下限~105~d|95% 上限~105~d|测试最高~132|与最高差 (点)~119~d|逐种子对六基线~145|含 Full B 胜次~128',
 listed.map((v,i)=>{const k=i+8;return [sz(v.model),task(v.task),v.head==='single'?'常规':'多视图',mt(v.method),mt(v.validation_method),v.peer,v.avg,'=IF(COUNT(G'+k+':H'+k+')=2,H'+k+'-G'+k+',"n.a.")',v.validation_gap_lo,v.validation_gap_hi,mt(v.ref),v.gap,...countSix('repeat',v)]}),true)
 const q=one(await rows('repeat_primary'),x=>x.n===6)
 plan('主对照','FTC-R4+ 与验证优胜者的准确率差（百分点）','repeat_primary_seeds, repeat_primary',
 '每个种子先平均六个任务组合。两差之差为多视图减常规，含原验证选择的变化。双侧符号检验 p = '+Number(q.sign_p).toFixed(5)+'。',
 '训练种子~122~seed|常规头差值~173~d|多视图头差值~173~d|两差之差~173~d|比较轮次~132~i|组合数~130~i',
 g.map((v,i)=>{const k=i+8;return [v.seed,v.single,v.multi,'=IF(COUNT(C'+k+':D'+k+')=2,D'+k+'-C'+k+',"n.a.")',360,6]}))
}
const haveWindows=await has('window_summary')
A(draft||haveWindows)
if(haveWindows){
 const w=await rows('window_summary')
 const exposure=await rows('window_exposure')
 const mix=await rows('window_mix');A(mix.length===26 && mix.filter(row=>row.scope==='both').length===10 && mix.reduce((a,b)=>a+b.cases,0)===25920)
 A(w.length===60 && exposure.length===30)
 const b=w.map((d,i)=>{
  const r=i+8, a=exposure.filter(x=>x.deadline===d.deadline);A(a.length===6 && d.n===2592)
  const paired=one(mix,v=>v.scope==='both'&&v.model===d.model&&v.deadline===d.deadline)
  const part=d.method==='fedtwincast'?[paired.cases,paired.dn_ftc]:d.method==='local_projection'?[paired.cases,paired.dn_local]:['—','—']
  return [sz(d.model),d.deadline,mt(d.method),a.reduce((v,k)=>v+k.late24,0)/600,d.n,
     d.param_down,d.param_up,d.more,d.less,'=IF(AND(COUNT(F'+r+',J'+r+')=2,F'+r+'>0),J'+r+'/F'+r+',"n.a.")',
     d.delta_tail,d.f1_delta,d.peak_drop,d.bytes,...part]
 })
 plan('时限敏感性','同一批蜂窝轨迹在五档截止时间下的交付表现','window_exposure, window_summary, window_mix',
 '各档依同档原增益配对。漏收取末版，字节取 24 版均值。末两列只计本文和端侧投影都降低参数误差的交付，列出交集大小及其中的准确率下降次数。',
 '模型~80|时限 (ms)~92~i|规则~125|漏收率~101~pct|交付数~86~i|参数改善~96~i|参数受损~96~i|精度上升~96~i|精度下降~96~i|下降率~108~pct|末位一成差 (点)~139~d|宏 F1 差 (点)~117~d|最大跌幅 (点)~126~p|每版 (B)~110~b|交集大小~105~i|交集内下降~106~i',b,true)
}
const perMetric=await rows('joint_intervals'),bySeed=await rows('joint_seed')
A.equal(perMetric.length,288);A.equal(bySeed.length,576)
const gt=vs=>vs.filter(x=>x>1e-10).length
const joints=[]
for(const h of ['multi','single'])for(const b of ['wider','repeat'])for(const m of ['right','fedtwincast','low','shaped']){
 const fil=r=>r.panel===b&&r.head===h&&r.method===m
 const z=bySeed.filter(fil),u=perMetric.filter(fil)
 A.equal(z.length,36);A.equal(u.length,18)
 const avg=f=>{let a=u.filter(r=>r.metric===f);A.equal(a.length,6);return a.reduce((s,r)=>s+r.gap,0)/6}
 const sum=k=>z.reduce((s,r)=>s+r[k],0)
 A.equal(z.filter(r=>r.accuracy>1e-10&&r.macro>1e-10&&r.loss>1e-10).length,sum('joint'))
 A(z.every(r=>r.jointB<=r.joint))
 joints.push([h==='multi'?'多视图':'常规',b==='wider'?'首批':'复验',mt(m),avg('acc'),avg('f1'),avg('ce'),z.length,gt(z.map(r=>r.accuracy)),gt(z.map(r=>r.macro)),gt(z.map(r=>r.loss)),sum('joint'),m==='right'?'—':sum('jointB')])
}
plan('三指标配对','逐项均值与同一训练种子上的三项共同领先','joint_intervals, joint_seed',
 '各项与六种外部方法的最优值比较。均值按模型和任务等权。右侧按种子匹配，三项要求全部严格胜出，末列另加 Full B。相同种子跨任务复用，36 次比较不独立。',
 '分类头~90|批次~81|方案~134|准确率差 (点)~129~d|宏 F1 差 (点)~127~d|交叉熵降幅~111~d|配对数~84~i|准确率胜~95~i|宏 F1 胜~97~i|损失胜~92~i|三项胜~92~i|含 Full B 三项胜~143~i',joints)
const ov=[]
for(const name of ['overlap','isolated']){
 const tt=await rows(name+'_result')
 for(const m of ['q15','q30']){
  const r=one(tt,t=>t.model===m)
  A.equal(r.miss_serial-r.recovered+r.lost,r.miss_overlap)
  ov.push([name==='overlap'?'同机训练':'训练结束',sz(m),r.n,r.serial_p50,r.overlap_p50,r.serial_p95,r.overlap_p95,r.median_difference,r.faster,r.miss_serial,r.miss_overlap,r.recovered,r.lost])
 }
}
plan('调度计时','切换后首次发版的调度开销','overlap_result, isolated_result',
 '同一输入先后测单核和双核，第二批反转先后。配对节省为逐对单核减双核的中位数。1 秒计作超时。负载、时段均有变化，跨批差值不能归因于训练负载。',
 '测试条件~103|模型~80|配对数~85~i|单核 P50 (ms)~125~b|双核 P50 (ms)~125~b|单核 P95 (ms)~125~b|双核 P95 (ms)~125~b|配对节省 (ms)~129~d|双核更快~98~i|单核超时~100~i|双核超时~100~i|消除超时~94~i|新增超时~94~i',ov)
const face='Microsoft YaHei',wb=Workbook.create({defaultFont:face})
const paper='#183451',muted='#425970',soft='#E8EFF5',accent='#204786',line='#B6CBDB',ink='#162D40'
const fmt={seed:'0',exp:'0.00E+00;-0.00E+00;0',i:'#,##0',pct:'0.000%;-0.000%;0.000%',b:'#,##0.00',p:'#,##0.000',d:'+0.0000;-0.0000;0.0000'}
const col=i=>String.fromCharCode(64+i)
const sheet=wb.worksheets.add('主要结果'),saved=[]
for(const book of plans)book.sh=wb.worksheets.add(book.name)
const label=(s,r,c,x,color=ink,bold=false,size=10)=>{let a=s.getCell(r-1,c-1);a.values=[[x]];a.format.font={name:face,color,bold,size};return a}
const put=(s,r,c,txt)=>label(s,r,c,txt,muted,false,10)
const format=(s,l,r,cols)=>{
 const full=s.getRangeByIndexes(l-1,1,r-l+1,cols.length);full.format.font={name:face,size:10,color:ink}
 full.format.verticalAlignment='center';full.format.rowHeight=17
}
function frame(s,title,widths,n){
 s.showGridLines=false
 const len=widths.length
 s.getRange('A1:A'+n).format.columnWidth=2
 widths.forEach((w,i)=>s.getCell(1,i+1).format.columnWidthPx=w)
 format(s,1,n,widths)
 label(s,2,2,title,paper,true,14)
 s.getRangeByIndexes(1,1,1,len).format.borders={bottom:{color:line,style:'thin'}}
 s.getCell(1,1).format.rowHeight=26
 label(s,3,2,s.name,muted)
 s.getCell(3,1).format.rowHeight=6
 s.getCell(0,1).format.rowHeight=8
}
const schema=(s,r,items)=>{
 const a=s.getRangeByIndexes(r-1,1,1,items.length)
 a.values=[items];a.format.fill=soft;a.format.font={name:face,color:paper,bold:true,size:10}
 a.format.verticalAlignment='center';a.format.horizontalAlignment='center';a.format.rowHeight=24;a.format.wrapText=true
}
const expected=[]
for(const [idx,b] of plans.entries()){
 const {sh:s,name,title,cite,scope,spec,dat,flag}=b
 const n=dat.length+7,count=spec.length
 frame(s,title,spec.map(v=>v.w),n)
 put(s,5,2,scope)
 label(s,6,2,'数据源  '+cite.split(', ').map(a=>a+'.csv').join('，'),muted,false,10)
 label(s,7,1,' ','#ACBDCC')
 const range=s.getRangeByIndexes(7,1,dat.length,count)
 range.values=dat.map(r=>r.map(v=>typeof v==='string'&&v.startsWith('=')?null:v))
 if(flag){
  s.getRangeByIndexes(6,1,1,count).values=[spec.map(v=>v.title)]
  const t=s.tables.add('B7:'+col(count+1)+n,true,'ReviewRecords'+idx)
  t.style='TableStyleLight1';t.showFilterButton=true;t.showBandedRows=false
 }
 schema(s,7,spec.map(v=>v.title))
 for(let k=0;k<count;k++){
  const r=s.getRangeByIndexes(7,k+1,dat.length,1)
  const f=spec[k].f
  if(f!=='s'){r.setNumberFormat(fmt[f]);r.format.horizontalAlignment=(name==='时限敏感性'&&k===1)?'center':'right'}
  else r.format.horizontalAlignment=spec[k].title.includes('逐种子')||spec[k].title.includes('胜次')||['测试对照','最强基线','测试最高','实现','阶段'].includes(spec[k].title)?'center':'left'
  if(typeof dat[0][k]==='string'&&dat[0][k][0]==='='){
   A(dat.every(z=>z[k][0]==='='))
   r.formulas=dat.map(z=>[z[k]])
  }
 }
 for(let k=0;k<dat.length;k++){
  const d=dat[k]
  if(d.includes('FedTwinCast')){
   const z=s.getRangeByIndexes(k+7,1,1,count)
   z.format.font={name:face,size:10,color:accent,bold:true}
   z.format.fill='#EFF4FB'
  }
  if(k>0&&name==='分类头对照'&&k%10===0)s.getRangeByIndexes(k+7,1,1,count).format.borders={top:{color:line,style:'thin'}}
 }
 if(dat.length>10){s.freezePanes.freezeRows(7);s.freezePanes.freezeColumns(2)}
 saved.push([name,'A1:'+col(count+1)+Math.min(n,19)])
}

frame(sheet,'FedTwinCast 的逐台保护、交付成本与训练表现',[166,131,134,134,134,123,114],36)
sheet.tabColor=accent
const band=(r,title)=>{
 label(sheet,r,1,' ','#ACBDCC')
 const a=sheet.getRange('B'+r+':H'+r)
 a.format.fill=soft
 a.format.borders={preset:'outside',style:'thin',color:line}
 label(sheet,r,2,title,paper,true)
 sheet.getCell(r-1,1).format.rowHeight=21
 sheet.getCell(r,1).format.rowHeight=6
}
const dataLine=(n,title,src,row,fields,formats)=>{
 label(sheet,n,2,title,paper,true)
 let block=sheet.getRange('C'+n+':H'+n)
 block.formulas=[fields.split('').map(letter=>"='"+src+"'!"+letter+row)]
 block.format.horizontalAlignment='right'
 formats.split(' ').forEach((f,i)=>sheet.getCell(n-1,2+i).setNumberFormat(fmt[f]))
}
band(5,'5G 回放的逐台判定与参数变化')
schema(sheet,7,['规则','候选数','误通过','误拒绝','改善版次','受损版次','同次改善'])
for(let i=0;i<protect.length;i++)dataLine(8+i,protect[i][0],'逐台检验',8+i,'CDEFGH','i i i i i i')
put(sheet,13,2,'前三列按候选计，后三列按终端版次计。同次改善指该规则与联合检验都降低了同一台终端在同一版的参数误差。')
band(15,'蜂窝回放的终端分类结果，30 ms，第 24 版')
schema(sheet,17,['模型与配置','均值 (%)','最低一成 (%)','宏 F1 (%)','精度下降率','最大跌幅 (点)','每版 (B)'])
let start=18
for(const size of ['1.5B','3B'])for(const name of ['原增益','端侧投影','FedTwinCast']){
 const row=p.findIndex(a=>a[0]===size&&a[1]===name);A(row>=0)
 dataLine(start++,size+' '+name,'终端表现',row+8,'JLMI NO'.replace(' ',''),'p p p pct p b')
}
put(sheet,24,2,'同一测试分片上与原增益配对。第 24 版每种模型合计 2,592 次终端交付。通信量按 24 版下行和反馈的每版平均值计。')
put(sheet,25,2,'下降率为各终端本版准确率低于原增益的比例。即使参数误差不增加，准确率仍可能下降。')
const spreadCells=[]
band(27,'相对外部基线的平均准确率差（百分点）')
schema(sheet,29,['训练配置','常规头 · 首批','多视图 · 首批','常规头 · 复验','多视图 · 复验','同字节 · 首批','同字节 · 复验'])
const entriesOf=tab=>plans.find(b=>b.name===tab)?.dat||[]
function spread(r,colno,tab,letter,cond,valueFrom){
 const inputs=entriesOf(tab).map((rec,i)=>[rec,i+8]).filter(([v])=>cond(v))
 const cell=sheet.getCell(r-1,colno-1)
 const addr=col(colno)+r
 cell.format.horizontalAlignment='right'
 if(inputs.length===0){
  A(draft||colno===8&&r!==33)
  cell.values=[[draft?'待核':'未复跑']];cell.format.font={name:face,color:muted,size:10}
  return
 }
 A.equal(inputs.length,6,addr)
 const refs=inputs.map(([v,n])=>"'"+tab+"'!"+letter+n).join(',')
 cell.formulas=[['=IF(COUNT('+refs+')=6,AVERAGE('+refs+'),"n.a.")']]
 cell.setNumberFormat(fmt.d)
 spreadCells.push([addr,inputs.map(([v])=>valueFrom(v)).reduce((a,b)=>a+b,0)/6])
}
for(const [i,m] of ['right','fedtwincast','low','shaped'].entries()){
 const nm=mt(m),r=i+30
 label(sheet,r,2,nm,paper,true)
 for(const [k,h] of ['常规','多视图'].entries()){
  spread(r,3+k,'选参对照','L',v=>v[0]==='七档'&&v[3]===h&&v[4]===nm,v=>v[9]-v[8])
  spread(r,5+k,'新种子复验','M',v=>v[2]===h&&v[3]===nm,v=>v[11])
  spread(r,7+k,'同字节预算','K',v=>v[0]===(k===0?'首批':'复验')&&v[3]===nm,v=>v[8]-v[7])
 }
}
put(sheet,34,2,'前四列固定 360 轮，每个分类头分别等额搜索七档学习率。后两列共用多视图头，以 FTC-R4+ 的总字节为限，轮数可不同。')
put(sheet,35,2,'每组先取六种外部方法的最高均值，同字节下另比较三种位宽。再将两种模型与三项任务的六组差值等权平均。正值表示领先。')
put(sheet,36,2,'训练复验与同字节复验各用一批新种子。未复跑表示该对照没有第二批记录。逐个种子的胜平负见选参对照与新种子复验。')
saved.unshift(['主要结果','A1:H36'])
wb.worksheets.setActiveWorksheet(sheet.name)
wb.recalculate()
const filename=path.join(out,'FedTwinCast-Review.xlsx')
const xlsx=await SpreadsheetFile.exportXlsx(wb)
await xlsx.save(filename)
const savedW=await SpreadsheetFile.importXlsx(await FileBlob.load(filename))
const view=savedW.worksheets
const peek=(n,a)=>view.getItem(n).getRange(a).values[0][0]
const same=(a,b,desc='')=>typeof b==='number'?A(typeof a==='number'&&Math.abs(a-b)<1e-8*(1+Math.abs(b)),[desc,a,b].join(' ')):A.equal(a,b,desc)
for(const [j,info] of saved.entries()){
 const [tab,area]=info
 const page=view.getItemAt(j)
 A.equal(tab,page.name);A.equal(peek(tab,'B3'),tab)
 const part=await savedW.inspect({kind:'table',sheetId:tab,range:'B7:H10',include:'values,formulas',tableMaxCols:7,tableMaxRows:4,maxChars:1100})
 A(part.ndjson.length>50,tab)
 if(j){
  const b=plans[j-1],z=page.getRangeByIndexes(7,1,b.dat.length,b.spec.length)
  const grid=z.values,formula=z.formulas
  b.dat.forEach((r,i)=>r.forEach((v,k)=>{
    if(typeof v==='string'&&v.startsWith('=')){
     A(formula[i][k]&&formula[i][k].replace(/^=/,'')===v.slice(1),[tab,i,k,v,formula[i][k]])
     let first=r[k-1]
     let target
     switch(tab){
      case '逐台检验':target=r[4]?r[6]/r[4]:'n.a.';break
      case '终端表现':target=r[6]/r[2];break
      case '连续运行':target=r[7]/r[1];break
      case '确认容量':target=r[3]?r[4]/r[3]:'n.a.';break
      case '通信成本':target=k===8?r.slice(4,8).reduce((a,x)=>a+x):k===9?r.slice(1,8).reduce((a,x)=>a+x):r.slice(1,8).reduce((a,x)=>a+x)/fee.down-1;break
      case '链路对照':target=100*(r[4]-r[5])/r[3];break
      case '时限敏感性':target=r[8]/r[4];break
      case '反馈对照':target=r[4]-r[5];break
      default:target=first-r[k-2]
     }
     same(grid[i][k],target,[tab,i,k])
    }else same(grid[i][k],v,[tab,i,k])
  }))
 }
 const blob=await savedW.render({sheetName:tab,range:area,scale:1,format:'png'})
 await writeFile(path.join(work,'tab'+j+'.png'),new Uint8Array(await blob.arrayBuffer()))
}
const inspect=await savedW.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:150},summary:'errors'})
A(!/#(DIV|VALUE|REF|NAME|N\/A|NULL|NUM|SPILL|CALC)/.test(inspect.ndjson),inspect.ndjson.slice(0,200))
for(const [ref,target]of Object.entries({E12:0,F12:57738,G12:0,H11:57639,F20:63/2592,F23:26/2592,H20:fee.per_release,C20:p[4][8]}))same(peek('主要结果',ref),target,ref)
for(const [a,v] of spreadCells)same(peek('主要结果',a),v,a)
A(draft||spreadCells.length===21)
same(peek('通信成本','K10'),fee.full);same(peek('通信成本','L10')*100,fee.extra_pct)
let u=view.getItem('终端表现'),which='H'+(p.findIndex(r=>r[0]==='1.5B'&&r[1]==='FedTwinCast')+8)
let cell=u.getRange(which)
for(const [v,expect]of [[26,26/2592],[0,0],[null,'n.a.'],[63,63/2592]]){
 cell.values=[[v]];savedW.recalculate();same(peek('主要结果','F20'),expect,'trial '+v)
}
console.log(JSON.stringify({filename,tabs:saved,rows:plans.map(q=>q.dat.length)}))
