/* 演示数据：后端未启动时的完整离线回退，保证页面静态打开也能交互。 */
window.DEMO = (function () {
  const INTENTS = [
    ['listing_optimization', 'Listing 优化', 'Listing', '#6366f1', 'listing_playbook', ['warehouse','coordinator'], 1200],
    ['keyword_mining', '关键词挖掘', '关键词', '#0ea5e9', 'keyword_corpus', ['settlement','coordinator'], 900],
    ['compliance_check', '商品合规', '合规', '#f59e0b', 'compliance_rules', ['risk','coordinator'], 800],
    ['order_fulfillment', '订单履约', '履约', '#22c55e', 'order_fulfillment_sop', ['inventory','service','coordinator'], 1000],
    ['inventory_replenishment', '库存补货', '补货', '#eab308', 'inventory_replenishment_rules', ['inventory','coordinator'], 900],
    ['ad_optimization', '广告分析', '广告', '#ef4444', 'ad_strategy', ['settlement','risk'], 1300],
    ['review_insight', '评论分析', '评论', '#8b5cf6', 'review_insights', ['service','risk'], 1100],
    ['buyer_after_sales', '买家售后', '售后', '#14b8a6', 'message_sop', ['service','inventory','coordinator'], 700],
  ];
  const AGENTS = [
    ['coordinator','运营总控 Agent','拆解亚马逊运营目标，编排内容、合规、售后、广告与库存履约资源并汇总结论','#6366f1',['knowledge_search','asin_lookup','review_insight','risk_score']],
    ['warehouse','Listing 优化 Agent','标题、五点、A+ 结构化优化与关键词埋词布局','#14b8a6',['listing_draft','keyword_research']],
    ['risk','商品合规 Agent','禁词、夸大宣传、侵权风险研判与人工审批触发','#f59e0b',['compliance_check','risk_score']],
    ['service','买家售后 Agent','买家消息回复、退换货、差评洞察与满意度闭环','#ec4899',['review_insight','knowledge_search']],
    ['settlement','广告分析 Agent','ACoS 诊断、竞价调整、否定关键词与预算分析','#8b5cf6',['ad_optimize','keyword_research']],
    ['inventory','库存履约 Agent','订单状态追踪、异常件处置、FBA 库存健康与补货建议','#22c55e',['order_lookup','fba_inventory','replenishment_advice']],
  ];
  const HARNESS = [
    ['instruction','指令子系统','角色提示词、约束与输出契约'],
    ['tool','工具子系统','Function Calling 工具注册与调用审计'],
    ['environment','环境子系统','集合白名单、循环上限与超时护栏'],
    ['state','状态子系统','任务状态机、检查点与断点续跑'],
    ['feedback','反馈子系统','Reflection、补充检索与降级判定'],
  ];
  const TOOLS = [
    ['knowledge_search','按词项检索亚马逊运营知识库，返回命中文档与 ID'],
    ['asin_lookup','查询 ASIN 商品快照：标题、评分、Review、BSR、价格与 FBA'],
    ['keyword_research','从词根扩展长尾词与场景词，输出埋词建议'],
    ['listing_draft','生成标题、五点与 A+ 模块草稿并标注出处'],
    ['compliance_check','扫描 Listing 禁词、夸大宣传、侵权风险并给出替换'],
    ['review_insight','对评论做情感与主题聚类，输出 Top 痛点'],
    ['risk_score','按违规等级与证据充分度输出合规风险评分'],
    ['ad_optimize','诊断 ACoS 并输出竞价调整与否定词建议'],
    ['order_lookup','查询订单履约状态、承运商、运单号与异常件'],
    ['fba_inventory','查询 FBA 可售、在途与预留库存'],
    ['replenishment_advice','按销量、在途与提前期输出补货点和建议补货量'],
  ];
  const DOCS = [
    ['KB-001','亚马逊 Listing 标题撰写规范','listing_playbook','listing_optimization','亚马逊商家品牌规范 2026Q1','标题结构为品牌名+核心关键词+关键属性+适用场景+型号，长度控制在 80 字符内。核心词前置，禁止重复堆词、促销符号与主观评价词（best/No.1/perfect）。',['标题','核心关键词','字符'],'2026-01-18'],
    ['KB-002','五点描述与 A+ 内容规范','listing_playbook','listing_optimization','亚马逊内容质量指南 2026','五点每点 100-200 字符，首点写核心卖点，后续覆盖材质、场景、规格、售后。禁止价格、促销与主观夸大。A+ 用图文模块呈现参数与场景。',['五点','A+','卖点'],'2026-01-22'],
    ['KB-003','关键词挖掘与搜索词布局','keyword_corpus','keyword_mining','搜索词运营手册 V4.1','关键词分大词、长尾词、场景词三层。词源包括 ABA 报告、搜索词报告、竞品 Listing、Q&A 与评论。埋词优先级标题>五点>Search Terms>A+。',['ABA','长尾词','埋词'],'2026-01-15'],
    ['KB-005','亚马逊禁词与夸大宣传红线','compliance_rules','compliance_check','合规风控词库 V6.3','绝对化用语 best/No.1/perfect/guaranteed 一律拦截；医疗功效词 cure/FDA approved 拦截；平台背书 Amazon choice 无授权不得使用。命中即输出替换建议。',['禁词','夸大宣传','替换建议'],'2026-01-25'],
    ['KB-007','差评情感分析与痛点归因','review_insights','review_insight','评论洞察方法库 V3.2','对 1-3 星评论按情感极性与主题二维标注，按影响面×严重度输出 Top 5 痛点。同一痛点 30 日新增超过 10 条触发产品迭代工单。',['差评','情感','痛点'],'2026-01-24'],
    ['KB-009','买家售后回复 SOP 与时效','message_sop','buyer_after_sales','客服响应规范 2026Q1','买家站内信首响不超过 24 小时（Prime 12 小时）。回复结构为确认诉求→核对订单→给出方案→明确时效→跟进闭环。禁止引导站外交易。',['站内信','首响','退货'],'2026-01-21'],
    ['KB-011','广告竞价与 ACoS 优化策略','ad_strategy','ad_optimization','广告投放优化手册 V5.0','ACoS=广告花费/广告销售额。高于毛利率阈值的词降价 10-20%，低于阈值且转化稳定的提价 10-15%。单次预算变动不超过 20%。',['ACoS','TACoS','竞价'],'2026-01-23'],
    ['KB-013','订单履约状态与时效 SOP','order_fulfillment_sop','order_fulfillment','订单履约操作规范 2026','订单状态为 Pending→Unshipped→Shipped→Delivered。迟发率红线 4%、取消率 2.5%、有效追踪率 95%。轨迹停滞超 72 小时按异常件升级。',['订单','迟发率','异常件'],'2026-01-24'],
    ['KB-015','FBA 库存健康与补货点计算','inventory_replenishment_rules','inventory_replenishment','FBA 补货管理规范 2026','补货点=日均销量×（提前期+入仓缓冲）+安全库存。可售天数低于提前期+7 天触发断货预警，在途库存须计入可用预测。',['补货点','可售天数','断货'],'2026-01-25'],
    ['KB-016','断货预警与补货审批流','inventory_replenishment_rules','inventory_replenishment','库存异常处理 SOP 2026','先核对在途与预留库存，再判断站点调拨。补货单需列明 SKU、数量、到仓日与责任方，超阈值金额触发人工审批。',['断货','补货单','审批'],'2026-01-15'],
  ];
  const EXAMPLES = [
    '帮我优化一款蓝牙耳机的亚马逊标题和五点描述',
    'Listing 里用了 best 和 No.1，帮我做商品合规校验并给出替换建议',
    '广告 ACoS 35% 高于毛利率，怎么调竞价和加否定词？',
    '订单显示已发货但物流轨迹停滞，异常件怎么处置？',
    '这款 SKU 可售天数只剩 12 天，要不要补货？',
  ];
  const SAMPLES = [
    ['EV-01','帮我写一个蓝牙耳机的标题和五点描述','listing_optimization',['KB-001','KB-002']],
    ['EV-02','关键词怎么埋词，Search Terms 有什么限制','keyword_mining',['KB-003','KB-004']],
    ['EV-03','Listing 写 best 和 No.1 会不会违规','compliance_check',['KB-005','KB-006']],
    ['EV-04','订单轨迹停滞三天怎么处置','order_fulfillment',['KB-013','KB-014']],
    ['EV-05','FBA 可售天数怎么算，何时补货','inventory_replenishment',['KB-015','KB-016']],
    ['EV-06','广告 ACoS 35% 怎么调竞价和否定词','ad_optimization',['KB-011','KB-012']],
    ['EV-07','差评集中在尺寸不符怎么归因和改进','review_insight',['KB-007','KB-008']],
    ['EV-08','买家要求退货，站内信怎么回复','buyer_after_sales',['KB-009','KB-010']],
  ];
  const EDGES = [
    ['Listing','依赖','关键词挖掘'],['Listing','受约束于','商品合规'],
    ['关键词挖掘','来源于','搜索词报告'],['关键词挖掘','汇入','广告分析'],
    ['商品合规','拦截','夸大宣传'],['评论分析','提炼','差评痛点'],
    ['买家售后','引用','订单履约'],['订单履约','追踪','物流轨迹'],
    ['库存补货','触发','断货预警'],['广告分析','依赖','ACoS'],
  ].map(e => ({source:e[0], relation:e[1], target:e[2]}));

  const docObjects = () => DOCS.map(d => ({
    doc_id:d[0], title:d[1], collection:d[2], intent:d[3], source:d[4],
    content:d[5], tags:d[6], entities:[], authority:0.9, updated_at:d[7],
    positive_feedback:24, negative_feedback:1,
  }));
  const intents = () => INTENTS.map(i => ({
    intent:i[0], label:i[1], short:i[2], color:i[3], collection:i[4],
    agents:i[5], slo_ms:i[6], description:'亚马逊' + i[1] + '场景的知识检索与决策辅助',
  }));
  const agents = () => AGENTS.map(a => ({role:a[0], label:a[1], desc:a[2], color:a[3], tools:a[4], short:a[1].slice(0,3)}));
  const harness = () => HARNESS.map(h => ({key:h[0], label:h[1], desc:h[2]}));
  const tools = () => TOOLS.map(t => ({name:t[0], description:t[1]}));
  const metrics = () => ({
    request_total: 128, success_rate: 0.984, latency_avg_ms: 842,
    latency_p95_ms: 1360, token_total: 186420, token_avg: 1456,
    guardrail_blocked: 2,
    latency_series: [610,720,690,910,830,760,1020,880,790,940,860,1010,930,880,1120,980,910,840,1060,970,900,1150,1020,940],
    component_latency: {intent:{count:128,avg_ms:38},retrieval:{count:128,avg_ms:186},agents:{count:128,avg_ms:312},llm:{count:128,avg_ms:246},guardrail:{count:128,avg_ms:12},memory:{count:128,avg_ms:48}},
  });
  const report = () => ({
    report_id:'report_demo_01', created_at:'2026-02-11T10:20:00', case_count:8,
    aggregates:{recall_at_k:0.92,mrr:0.86,answer_relevance:0.89,faithfulness:0.83,noise_rate:0.14,latency_p95_ms:1180,judge_score:0.88,pass_rate:0.875},
    baseline_delta:{recall_at_k:0.26,mrr:0.30,faithfulness:0.19,answer_relevance:0.28,noise_rate:-0.26,latency_p95_ms:-1920,judge_score:0.21},
    passed:true,
    thresholds:{recall_at_k:0.70,mrr:0.60,faithfulness:0.55,answer_relevance:0.65,noise_rate:0.40,latency_p95_ms:2500},
    cases:SAMPLES.map((s,i) => ({
      sample_id:s[0], query:s[1], recall_at_k:i===5?0.5:1,
      reciprocal_rank:i%3===0?0.5:1, answer_relevance:0.82+(i%3)*0.05,
      faithfulness:0.78+(i%4)*0.04, noise_rate:0.1+(i%3)*0.05,
      latency_ms:820+i*47, judge_score:0.84+(i%4)*0.03,
      passed:i!==5,
    })),
  });

  function bootstrap() {
    const collections = {};
    docObjects().forEach(d => collections[d.collection] = (collections[d.collection]||0)+1);
    return {
      app:{name:'亚马逊智能运营平台', version:'1.0.0', architecture:['interfaces','application','domain','infrastructure'],
           stack:['Python','FastAPI','LangGraph','BERT','BGE-M3','BGE-Reranker','PostgreSQL','Neo4j','Milvus','Redis','Qwen3','LoRA','vLLM','Prometheus','Grafana']},
      intents:intents(), agents:agents(), harness:harness(), tools:tools(),
      loop:{max_loops:3, phases:['PLAN','ROUTE','ACT','OBSERVE','REFLECT','SYNTHESIZE']},
      knowledge:{total:16, collections, graph_edges:16, vector_version:1, docs:docObjects()},
      examples:EXAMPLES, metrics:metrics(),
      memory:{sessions:12,turns:46,tasks:12,facts:28,outbox:16,approvals:3,idempotency_keys:9,
              cache:{size_l1:24,size_l2:24,size_l3:24,hits:{L1_exact:38,L2_semantic:12,L3_result:7},misses:71,hit_rate:0.445,last_level:'L1_exact'}},
      evaluation:{badcases:3, training_items:3, samples:8, reports:[report()]},
      settings:{intent_high_confidence:0.72, intent_accept_threshold:0.38, rrf_k:60, context_budget_tokens:1100},
    };
  }

  function pickIntent(query) {
    const rules = [
      [/标题|五点|A\+|文案|描述|优化|listing/,'listing_optimization'],[/关键词|埋词|搜索词|Search Terms|keyword/,'keyword_mining'],
      [/禁词|违规|侵权|夸大|best|No\.1|合规/,'compliance_check'],
      [/订单|发货|物流|配送|签收|轨迹|追踪|迟发|异常件|履约/,'order_fulfillment'],
      [/库存|补货|断货|可售|在途|周转|FBA|入仓/,'inventory_replenishment'],
      [/广告|ACoS|竞价|CPC|否定词|ROAS/,'ad_optimization'],[/差评|评论|情感|痛点|review/,'review_insight'],
      [/售后|退款|退货|换货|补发|买家|站内信|消息|message/,'buyer_after_sales'],
    ];
    const hits = [];
    for (const [re, key] of rules) if (re.test(query)) hits.push(key);
    return hits.length ? hits : ['listing_optimization'];
  }

  function chat(query, sessionId) {
    const keys = pickIntent(query);
    const primary = INTENTS.find(i => i[0] === keys[0]);
    const distribution = INTENTS.map((i, idx) => ({
      intent:i[0], label:i[1], color:i[3],
      score: idx === INTENTS.indexOf(primary) ? 0.93 : keys.includes(i[0]) ? 0.81 : 0.09 + idx*0.006,
    })).sort((a,b) => b.score-a.score);
    const multi = keys.length > 1;
    const strategy = multi ? 'parallel' : 'single';
    const docs = docObjects().filter(d => keys.includes(d.intent));
    const context = (docs.length ? docs : docObjects().slice(0,3)).slice(0,5).map((d,i) => ({
      doc_id:d.doc_id, title:d.title, source:d.source, collection:d.collection, intent:d.intent,
      snippet:d.content.slice(0,88)+'…', content:d.content, tags:d.tags,
      rrf_score:0.048-i*0.006, rerank_score:0.88-i*0.09,
      channels: i===0 ? ['dense','bm25','sparse','graph'] : ['dense','hyde'], rank:i+1,
    }));
    const phases = ['PLAN','ROUTE','ACT','OBSERVE','REFLECT','SYNTHESIZE'];
    const roles = ['coordinator','warehouse','risk','service','settlement','inventory'].slice(0, multi?4:3);
    const steps = [];
    phases.forEach((ph, pi) => {
      (ph === 'ACT' || ph === 'OBSERVE' ? roles : ['harness']).forEach((role, ri) => {
        steps.push({
          index:steps.length+1, loop:1, role, phase:ph,
          title:role==='harness'?{'PLAN':'任务规划','ROUTE':'动态路由','REFLECT':'反馈评估','SYNTHESIZE':'结论汇总'}[ph]:'专业 Agent 执行',
          detail:ph==='ACT'?'已完成证据校验与工具回执，输出结构化结论':ph==='OBSERVE'?'调用 compliance_check、risk_score 等工具':'证据充分，退出 Loop 进入汇总',
          status:'ok', duration_ms: 12+pi*7+ri*3, tool:ph==='OBSERVE'?'risk_score':'', confidence:0.78+ri*0.03,
        });
      });
    });
    const answer = [
      '**结论速览**（识别意图：'+keys.map(k=>INTENTS.find(i=>i[0]===k)[1]).join('、')+'）',
      '根据亚马逊平台政策与运营 SOP，当前场景需先核对证据与工具回执，再按合规口径输出可执行结论；涉及政策、竞价与合规的判断均以所引知识片段生效日期为准。',
      '', '**依据与口径**',
      ...context.slice(0,3).map((d,i)=>'['+(i+1)+'] '+d.title+'（'+d.source+'，2026-01）：'+d.content.slice(0,72)+'。'),
      '', '**处置建议**',
      '1. 按亚马逊规则校验 Listing 标题、五点与关键词布局，核心词前置且不堆词。',
      '2. 执行禁词与侵权校验，命中高风险词必须替换并转人工复核。',
      '3. 广告场景按 ACoS 与毛利率阈值调整竞价，补充否定词并同步Listing埋词。',
      '', '**Agent 协同结论**',
      '- 运营总控 Agent：按 '+strategy+' 策略分发 '+roles.length+' 个子任务，已聚合工具回执。',
      '- 合规审核 Agent：风险评分 0.46（P2），命中高风险须人工审批。',
      '', '**风险与人工审批**',
      '禁止夸大宣传、操纵评论与引导站外交易；侵权与政策结论须留存审批记录。',
      '本轮检索策略 `'+strategy+'`，采纳 '+context.length+' 条证据，综合置信度 0.82。',
    ].join('\n');
    return {
      request_id:'req_demo_'+Date.now().toString(36), session_id:sessionId||'sess_demo_01',
      trace_id:'demo0'+Date.now().toString(16), answer, blocked:false,
      intent:{intent:primary[0],label:primary[1],confidence:distribution[0].score,model:'amazon-ops-multi-label-ft-v1',latency_ms:36},
      distribution, route:{strategy, intents:keys, labels:keys.map(k=>INTENTS.find(i=>i[0]===k)[1]),
        collections:[...new Set(keys.map(k=>INTENTS.find(i=>i[0]===k)[4]))], agents:roles,
        needs_clarification:false, reason:multi?'识别到并发意图，按意图并行分发检索入口与专业 Agent。':'主意图置信度高于阈值，单路精确路由。'},
      retrieval:{
        variants:[{kind:'simplified',text:query},{kind:'hyde',text:'假设答案：亚马逊运营 SOP 包含平台政策、合规口径、执行步骤与升级路径'},
                  {kind:'sub_query',text:query},{kind:'graph',text:'Listing 合规校验 关键词挖掘'}],
        candidate_count:42, channel_stats:{dense:8,sub_query:8,hyde:8,sparse:8,bm25:6,graph:4},
        fused:context, reranked:context, context, graph_entities:['Listing','合规校验','关键词挖掘'],
        trimmed:2, context_tokens:864, latency_ms:186,
      },
      agents:{task_id:'task_demo',query,intents:keys,plan:roles.map((r,i)=>({index:i+1,role:r,action:'专业决策',tool:'risk_score',reason:'按路由分发'})),
        steps, loops:1, status:'completed', warnings:[], confidence:0.82,
        outputs:roles.map(r=>({role:r,label:(agents().find(a=>a.role===r)||{}).label||r,content:'已完成证据校验并输出结构化结论。',confidence:0.82,citations:context.slice(0,2).map(d=>d.doc_id),tool_calls:['risk_score'],needs_more_evidence:false,risk_note:''})),
        tool_audit:[]},
      trace:{trace_id:'demo',spans:steps.slice(0,10).map((s,i)=>({trace_id:'demo',span_id:'span_'+i,parent_id:null,name:s.phase,service:'LangGraph',duration_ms:s.duration_ms,status:'ok',attributes:{},started_at:''})),exporters:['Langfuse','LangSmith']},
      metrics:{latency_ms:842,tokens:1456,prompt_tokens:912,completion_tokens:544,snapshot:metrics()},
      guardrail:{allowed:true,risk_level:'none',rules:[],sanitized_text:answer,action:'pass'},
      evaluation:{recall_at_k:1,reciprocal_rank:1,answer_relevance:0.89,faithfulness:0.83,noise_rate:0.14,
        judge:{score:0.88,verdict:'pass',reasons:['答案结构完整，覆盖操作建议','结论附可追溯证据']},
        evidence_count:context.length,agent_confidence:0.82,verdict:'pass'},
      memory:{session_turns:3,facts:28,forgotten:0,action_logs:14,outbox:16,approvals:3,cache:{hit_rate:0.445}},
      cache:{hit:false,level:'miss',hit_rate:0.445},
      warnings:[], latency_ms:842, tokens:1456, model:'Qwen3-14B / vLLM (local-proxy)',
    };
  }

  function dashboard() {
    return {
      metrics:metrics(),
      alerts:[
        {metric:'latency_p95_ms',threshold:2500,comparator:'gt',severity:'critical',description:'P95 推理延迟超过红线',current:1360,fired:false},
        {metric:'success_rate',threshold:0.95,comparator:'lt',severity:'warning',description:'请求成功率低于 95%',current:0.984,fired:false},
        {metric:'token_total',threshold:32768,comparator:'gt',severity:'info',description:'Token 消耗接近预算',current:186420,fired:true},
      ],
      trace:{trace_id:'demo',spans:phasesSpans(),exporters:['Langfuse','LangSmith']},
      prometheus:'# HELP aiops_requests_total Total AI orchestration requests\n# TYPE aiops_requests_total counter\naiops_requests_total 128\n# HELP aiops_request_success_total Successful requests\naiops_request_success_total 126\n# HELP aiops_request_latency_ms Request latency\naiops_request_latency_ms 1360\n# HELP aiops_token_consumption_total Token consumption\naiops_token_consumption_total 186420\n',
      memory:{sessions:12,tasks:12,facts:28,outbox:16,approvals:3,idempotency_keys:9,cache:{size_l1:24,size_l2:24,size_l3:24,hits:{L1_exact:38,L2_semantic:12,L3_result:7},misses:71,hit_rate:0.445,last_level:'L1_exact'}},
      guardrail:{dfa_words:11,injection_patterns:12,exporters:['Langfuse','LangSmith']},
    };
  }
  function phasesSpans() {
    return [['chat_request','Gateway',842],['bert_intent_classifier','IntentClassifier',36],['prompt_guardrail_input','Guardrail',3],
      ['query_rewrite','AgenticRAG',24],['multi_recall','HybridRetrieval',96],['rrf_fusion','RRF',8],
      ['bge_reranker','BGE-Reranker',42],['context_trim','ContextBudget',6],
      ['multi_agent_harness','LangGraph',312],['qwen_vllm_generate','LLM',246],['online_evaluation','Eval',18],['memory_commit','PostgreSQL/Redis/Milvus',48]]
      .map((s,i)=>({trace_id:'demo',span_id:'span_'+i,parent_id:i===0?null:'span_0',name:s[0],service:s[1],duration_ms:s[2],status:'ok',attributes:{},started_at:''}));
  }
  function agentsView() {
    return {
      agents:agents(), harness:harness(), tools:tools(),
      loop:{max_loops:3,phases:['PLAN','ROUTE','ACT','OBSERVE','REFLECT','SYNTHESIZE'],degradation:'工具异常 → Agent 降级 → 协调 Agent 保守汇总'},
      environment:{allowed_collections:['listing_playbook'],max_loops:3,max_tool_calls_per_step:4,sandbox:true,network:'restricted'},
      checkpoints:[{task_id:'task_demo',status:'running',loops:1,steps:4},{task_id:'task_demo',status:'completed',loops:1,steps:12}],
      recent_tasks:[{task_id:'task_demo',status:'completed',payload:{route:'parallel',intents:['listing_optimization','compliance_check']}}],
      action_logs:[{log_id:'log_1',task_id:'task_demo',actor:'orchestrator',action:'chat_completed',detail:'strategy=parallel, loops=1',created_at:'2026-02-11T10:20:00'}],
      tool_audit:[{tool:'compliance_check',args:{query:'Listing best 违规'},ok:true,error:''}],
    };
  }
  function knowledge() { return {total:docObjects().length, docs:docObjects(), graph_edges:EDGES, vector_version:1}; }
  function evaluations() {
    return {
      reports:[report()],
      badcases:[
        {case_id:'bad_demo_1',session_id:'sess_demo_01',query:'Listing 里写 best 算违规吗',answer:'可保留，属于常见形容词',feedback_type:'correction',expected_answer:'best 属于绝对化用语，应替换为 highly rated',expected_doc_ids:['KB-005'],intent_hint:'compliance_check',status:'labeled',created_at:'2026-02-10T09:12:00'},
        {case_id:'bad_demo_2',session_id:'sess_demo_01',query:'广告 ACoS 35% 要不要降价',answer:'保持当前竞价观察',feedback_type:'human_fix',expected_answer:'ACoS 高于毛利率应降价 10-20%，单次不超 20%',expected_doc_ids:['KB-011'],intent_hint:'ad_optimization',status:'trained',created_at:'2026-02-09T16:40:00'},
      ],
      training_items:[{instruction:'Listing 里写 best 算违规吗',output:'best 属于绝对化用语，应替换为 highly rated',source:'用户纠偏记录',lora_target:'qwen3-32b-lora-adapter'}],
      samples:SAMPLES.map(s=>({sample_id:s[0],query:s[1],intent:s[2],expected_doc_ids:s[3],keywords:['政策','合规','口径']})),
      thresholds:{recall_at_k:0.70,mrr:0.60,faithfulness:0.55,answer_relevance:0.65,noise_rate:0.40,latency_p95_ms:2500},
      metrics:metrics(),
    };
  }
  function regression() { return {report:report(), trace:{trace_id:'reg_demo',spans:phasesSpans(),exporters:[]}, metrics:metrics()}; }

  return {bootstrap, chat, dashboard, agents:agentsView, knowledge, evaluations, regression};
})();
