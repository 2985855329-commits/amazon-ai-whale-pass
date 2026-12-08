/* 跨境智营 · AI 运营工作台 —— 视图渲染与交互（无构建依赖） */
(function () {
  'use strict';
  const API = '/api/v1';
  const S = {
    mode: 'live', boot: null, view: 'workbench', tab: 'trace',
    sessionId: '', sessions: [], messages: [], last: null, sending: false,
    dashboard: null, agentView: null, knowledge: null, evaluation: null,
    report: null, theme: 'light', intentFilter: '', kbQuery: '',
    listing: null, approvals: [], business: null, products: [],
  };
  const VIEW_TITLE = {
    workbench: '智能工作台', listing: 'Listing 工坊', business: '业务数据',
    knowledge: '知识底座', agents: 'Agent 编排', evaluation: '评估闭环', observability: '可观测性',
  };
  const $ = s => document.querySelector(s);
  const $$ = s => Array.prototype.slice.call(document.querySelectorAll(s));
  const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g,
    c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const icon = (name, cls) => `<svg${cls ? ' class="' + cls + '"' : ''}><use href="#i-${name}"/></svg>`;
  const num = (v, d = 2) => (Number(v) || 0).toFixed(d);
  const pct = v => Math.round((Number(v) || 0) * 100) + '%';
  const short = (v, n = 26) => { const s = String(v || ''); return s.length > n ? s.slice(0, n) + '…' : s; };

  async function api(path, options) {
    const res = await fetch(API + path, {
      headers: { 'Content-Type': 'application/json' }, ...(options || {}),
    });
    if (!res.ok) {
      let detail = '';
      try { const body = await res.json(); detail = body.detail || ''; } catch (e) { /* ignore */ }
      throw new Error('HTTP ' + res.status + (detail ? '：' + detail : ''));
    }
    return res.json();
  }
  async function safeApi(path, fallback) {
    if (S.mode === 'demo') return fallback();
    try { return await api(path); } catch (e) { return fallback(); }
  }
  function toast(message, warn) {
    const el = document.createElement('div');
    el.className = 'toast' + (warn ? ' warn' : '');
    el.innerHTML = icon(warn ? 'shield' : 'check') + '<span>' + esc(message) + '</span>';
    $('#toast-wrap').appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity .3s'; setTimeout(() => el.remove(), 320); }, 2600);
  }
  function setMode(mode) {
    S.mode = mode;
    const dot = $('#api-dot');
    dot.className = 'status-dot ' + (mode === 'live' ? 'online' : 'demo');
    $('#api-status').textContent = mode === 'live' ? '后端服务已连接' : '离线演示模式';
    $('#mode-chip').textContent = mode === 'live' ? 'LIVE' : 'DEMO';
  }
  function statCard(label, value, sub, ico) {
    return `<div class="stat-card"><div class="stat-top"><span>${esc(label)}</span>${icon(ico || 'layers')}</div>
      <div class="stat-value">${esc(value)}</div><div class="stat-sub">${sub || ''}</div></div>`;
  }
  function empty(text) {
    return `<div class="empty-state">${icon('spark')}<p>${esc(text)}</p></div>`;
  }
  function meter(v, color) {
    return `<div class="meter"><span style="width:${Math.min(100, Math.max(0, v * 100))}%;${color ? 'background:' + color : ''}"></span></div>`;
  }
  function metricRow(label, value, color) {
    return `<div class="metric-row"><span class="label">${esc(label)}</span>
      <span class="bar"><i style="width:${Math.min(100, Math.max(0, value * 100))}%;${color ? 'background:' + color : ''}"></i></span>
      <span class="value">${num(value, 2)}</span></div>`;
  }

  /* ----------------------- 工作台 ----------------------- */
  function renderQuick() {
    const list = (S.boot && S.boot.examples) || [];
    $('#quick-row').innerHTML = list.map((q, i) =>
      `<button class="quick-chip" data-example="${i}">${esc(short(q, 30))}</button>`).join('');
  }
  function renderWelcome() {
    return `<div class="welcome" id="welcome">
      <div class="welcome-icon">${icon('spark')}</div>
      <h3>亚马逊运营，一问即达</h3>
      <p>意图识别 → 混合检索 → 多 Agent 协同 → 证据可追溯的运营结论。支持 Listing 优化、关键词挖掘、商品合规、订单履约、库存补货、广告分析、评论分析与买家售后等多意图并发。</p>
      <div class="welcome-grid">
        <div class="welcome-card" data-example="1"><b>Listing 文案生成</b><small>标题、五点与 A+ 结构化创作</small></div>
        <div class="welcome-card" data-example="2"><b>合规风险校验</b><small>禁词、夸大宣传与侵权拦截</small></div>
        <div class="welcome-card" data-example="3"><b>广告 ACoS 优化</b><small>竞价诊断与否定词推荐</small></div>
        <div class="welcome-card" data-example="4"><b>订单履约追踪</b><small>物流异常件与库存补货预警</small></div>
      </div></div>`;
  }
  function renderAnswer(text) {
    return (text || '').split('\n').map(line => {
      if (!line.trim()) return '';
      const inline = t => esc(t).replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>')
        .replace(/`([^`]+)`/g, '<code>$1</code>');
      if (line.startsWith('**')) {
        return `<h4>${icon('spark')}${inline(line.replace(/\*\*/g, ''))}</h4>`;
      }
      const numbered = line.match(/^(\d+)\.\s+(.*)$/);
      if (numbered) return `<div class="num-line"><span class="num">${numbered[1]}</span><span>${inline(numbered[2])}</span></div>`;
      if (/^[-·]\s+/.test(line)) return `<div class="bullet"><span>${inline(line.replace(/^[-·]\s+/, ''))}</span></div>`;
      return `<p>${inline(line)}</p>`;
    }).join('');
  }
  function renderMessages() {
    const box = $('#messages');
    if (!S.messages.length) { box.innerHTML = renderWelcome(); return; }
    box.innerHTML = S.messages.map((m, i) => {
      if (m.role === 'typing') {
        return `<div class="msg ai"><div class="msg-avatar">${icon('spark')}</div>
          <div class="msg-body"><div class="bubble"><div class="typing"><i></i><i></i><i></i></div>
          <span style="font-size:11px;color:var(--muted)">正在分流意图、召回证据并调度 Agent…</span></div></div></div>`;
      }
      if (m.role === 'user') {
        return `<div class="msg user"><div class="msg-avatar">OP</div>
          <div class="msg-body"><div class="bubble">${esc(m.text)}</div></div></div>`;
      }
      const r = m.result || {};
      const intent = r.intent || {};
      const route = r.route || {};
      const ctx = (r.retrieval && r.retrieval.context) || [];
      return `<div class="msg ai"><div class="msg-avatar">${icon('spark')}</div>
        <div class="msg-body">
          ${r.blocked ? `<div class="bubble" style="border-color:var(--red)">${renderAnswer(r.answer)}</div>` : ''}
          ${!r.blocked ? `<div class="bubble">${renderAnswer(r.answer)}</div>` : ''}
          <div class="msg-meta">
            <span class="tag">${esc(intent.label || 'AI')} ${num(intent.confidence, 2)}</span>
            <span>路由 ${esc(route.strategy || '-')}</span><span>·</span>
            <span>${num(r.latency_ms, 0)} ms</span><span>·</span>
            <span>${esc(r.tokens || 0)} tokens</span>
            ${r.cache && r.cache.hit ? `<span class="chip">缓存 ${esc(r.cache.level)}</span>` : ''}
          </div>
          ${ctx.length ? `<div class="evidence-strip">${ctx.slice(0, 4).map((d, j) =>
            `<span class="evidence-pill"><b>[${j + 1}]</b>${esc(short(d.title, 14))}</span>`).join('')}</div>` : ''}
          <div class="msg-tools">
            <button class="icon-action" data-action="up" data-index="${i}">${icon('up')}正向样本</button>
            <button class="icon-action danger" data-action="down" data-index="${i}">${icon('down')}回流 Badcase</button>
            <span style="font-size:10px;color:var(--muted)">${esc((r.guardrail && r.guardrail.action) || 'pass')} · ${esc((r.evaluation && r.evaluation.verdict) || '')}</span>
          </div>
        </div></div>`;
    }).join('');
    box.scrollTop = box.scrollHeight;
  }
  async function sendMessage(text) {
    if (S.sending || !text.trim()) return;
    S.sending = true;
    $('#send-btn').disabled = true;
    S.messages.push({ role: 'user', text: text.trim() });
    S.messages.push({ role: 'typing' });
    renderMessages();
    let result;
    try {
      result = S.mode === 'live'
        ? await api('/chat', { method: 'POST', body: JSON.stringify({
            query: text.trim(), session_id: S.sessionId,
            use_cache: $('#cache-switch').checked,
          }) })
        : DEMO.chat(text.trim(), S.sessionId);
    } catch (e) {
      setMode('demo');
      result = DEMO.chat(text.trim(), S.sessionId);
      toast('后端未连接，已切换为演示模式', true);
    }
    S.messages.pop();
    S.messages.push({ role: 'ai', result });
    S.last = result;
    S.sessionId = result.session_id;
    if (!S.sessions.some(x => x.id === S.sessionId)) {
      S.sessions.unshift({ id: S.sessionId, title: short(text.trim(), 16), time: '刚刚' });
      renderSessions();
    }
    renderMessages();
    renderInsight(result);
    S.sending = false;
    $('#send-btn').disabled = false;
    if (S.dashboard) {
      S.dashboard.metrics = (result.metrics && result.metrics.snapshot) || S.dashboard.metrics;
      if (S.view === 'observability') renderObservability();
    }
  }
  function renderSessions() {
    const box = $('#session-list');
    if (!S.sessions.length) {
      box.innerHTML = `<div class="session-item">暂无会话<small>发送第一条问题开始</small></div>`;
      return;
    }
    box.innerHTML = S.sessions.map(s =>
      `<div class="session-item${s.id === S.sessionId ? ' active' : ''}" data-session="${esc(s.id)}">${esc(s.title)}<small>${esc(s.time)} · ${esc(s.id.slice(-6))}</small></div>`).join('');
  }
  async function submitFeedback(index, positive) {
    const m = S.messages[index];
    if (!m || !m.result) return;
    const r = m.result;
    const ids = ((r.retrieval && r.retrieval.context) || []).map(d => d.doc_id);
    const payload = {
      session_id: r.session_id, query: r.agents ? r.agents.query : (S.messages[index - 1] || {}).text || '',
      answer: r.answer,
      feedback_type: positive ? 'human_fix' : 'correction',
      expected_answer: '',
      expected_doc_ids: positive ? ids : [],
      negative_doc_ids: positive ? [] : ids,
      intent_hint: (r.intent || {}).intent || '',
    };
    if (S.mode === 'live') {
      try {
        const res = await api('/feedback', { method: 'POST', body: JSON.stringify(payload) });
        toast(`已回流 ${positive ? '正例' : '负例'} · 向量库 v${res.vector_version}`);
        if (S.evaluation) { S.evaluation.badcases.unshift(res.badcase); renderEvaluation(); }
      } catch (e) { toast('回流失败，请检查服务', true); }
    } else {
      S.evaluation = S.evaluation || DEMO.evaluations();
      S.evaluation.badcases.unshift({
        case_id: 'bad_local_' + Date.now().toString(36), session_id: payload.session_id,
        query: payload.query, answer: short(payload.answer, 30),
        feedback_type: payload.feedback_type, expected_answer: '',
        expected_doc_ids: payload.expected_doc_ids, intent_hint: payload.intent_hint,
        status: 'labeled', created_at: new Date().toISOString().slice(0, 19),
      });
      toast(`演示模式：已记录${positive ? '正向样本' : '负反馈'}并生成训练/评测样本`);
      if (S.view === 'evaluation') renderEvaluation();
      void fake;
    }
  }

  /* ----------------------- 洞察面板 ----------------------- */
  function renderInsight(r) {
    if (!r) return;
    const body = $('#insight-body');
    $$('#insight-tabs .tab').forEach(t => t.classList.toggle('active', t.dataset.tab === S.tab));
    if (S.tab === 'trace') body.innerHTML = insightTrace(r);
    else if (S.tab === 'evidence') body.innerHTML = insightEvidence(r);
    else body.innerHTML = insightEvaluation(r);
  }
  function insightTrace(r) {
    const d = r.distribution || [];
    const route = r.route || {};
    const steps = (r.agents && r.agents.steps) || [];
    return `<div class="section-label">意图分流 · ${esc((r.intent || {}).model || 'BERT')}</div>
      <div class="info-card"><div class="row"><span class="big">${esc((r.intent || {}).label || '-')}</span>
        <span class="chip">置信度 ${num((r.intent || {}).confidence, 2)}</span></div>
        ${meter((r.intent || {}).confidence || 0)}
        <div class="desc">策略 <b>${esc(route.strategy || '-')}</b> · ${esc(route.reason || '')}</div></div>
      <div class="section-label">全量意图分布</div>
      <div class="info-card">${d.slice(0, 6).map(x =>
        `<div class="dist-row"><span class="name">${esc(x.label)}</span>
         <span class="bar"><i style="width:${Math.min(100, x.score * 100)}%;background:${esc(x.color)}"></i></span>
         <span class="val">${num(x.score, 2)}</span></div>`).join('')}</div>
      <div class="section-label">Agent 执行轨迹 · ${esc(steps.length)} 步 / ${esc((r.agents || {}).loops || 1)} 轮 Loop</div>
      <div class="timeline">${steps.slice(0, 22).map(s =>
        `<div class="tl-item ${esc(s.status)}"><span class="tl-dot"></span>
          <div class="tl-top"><span class="tl-phase">${esc(s.phase)}</span><span>${esc(s.title)}</span>
          <span class="tl-ms">${num(s.duration_ms, 1)}ms</span></div>
          <div class="tl-detail">${esc(short(s.detail, 74))}</div></div>`).join('') || empty('暂无执行轨迹')}</div>`;
  }
  function insightEvidence(r) {
    const ret = r.retrieval || {};
    const docs = (ret.reranked || ret.context || []).slice(0, 7);
    const channels = ret.channel_stats || {};
    return `<div class="section-label">多路召回 · ${esc(ret.candidate_count || 0)} 个候选</div>
      <div class="info-card"><div class="channel-tags">${Object.keys(channels).map(c =>
        `<span>${esc(c)} · ${esc(channels[c])}</span>`).join('')}</div>
        <div class="desc">RRF 融合 → BGE-Reranker 精排 → 上下文裁剪 ${esc(ret.trimmed || 0)} 条，
        最终 ${esc(ret.context_tokens || 0)} tokens / ${num(ret.latency_ms, 0)} ms</div></div>
      <div class="section-label">查询改写</div>
      <div class="info-card">${(ret.variants || []).map(v =>
        `<div class="tl-detail"><b style="color:var(--primary)">${esc(v.kind)}</b> · ${esc(short(v.text, 60))}</div>`).join('')}</div>
      <div class="section-label">精排结果</div>
      ${docs.map(d => `<div class="evidence-card">
        <span class="rank">${esc(d.rank || '-')}</span><h5>${esc(d.title)}</h5>
        <div class="src">${esc(d.source || '')} · ${esc(d.collection || '')}</div>
        <div class="snippet">${esc(short(d.snippet || d.content, 108))}</div>
        <div class="score-row"><span>rerank</span><span class="bar"><i style="width:${Math.min(100, (d.rerank_score || 0) * 100)}%"></i></span>
          <b>${num(d.rerank_score, 3)}</b></div>
        <div class="channel-tags">${(d.channels || []).map(c => `<span>${esc(c)}</span>`).join('')}</div>
      </div>`).join('') || empty('本轮未召回证据')}`;
  }
  function insightEvaluation(r) {
    const e = r.evaluation || {};
    const g = r.guardrail || {};
    const mem = r.memory || {};
    const cache = r.cache || {};
    return `<div class="section-label">在线评估 · 六维指标</div>
      <div class="info-card"><div class="metric-list">
        ${metricRow('Recall@K', e.recall_at_k)}
        ${metricRow('MRR (RR)', e.reciprocal_rank)}
        ${metricRow('Answer Relevance', e.answer_relevance)}
        ${metricRow('Faithfulness', e.faithfulness)}
        ${metricRow('Noise Rate ↓', e.noise_rate, 'var(--amber)')}
        ${metricRow('Judge Score', (e.judge || {}).score)}
      </div></div>
      <div class="judge-box"><b>${icon('check')} 大模型 Judge：${esc(e.verdict || 'pass')}</b>
        <p>${esc(((e.judge || {}).reasons || []).join('；') || '结论与证据一致')}</p></div>
      <div class="section-label">安全护栏与记忆</div>
      <div class="info-card">
        <div class="desc">Prompt Guardrail：<b>${esc(g.action || 'pass')}</b>（风险 ${esc(g.risk_level || 'none')}）
        ${(g.rules || []).length ? '· 命中 ' + g.rules.map(esc).join('、') : ''}</div>
        <div class="desc">会话轮次 ${esc(mem.session_turns || 0)} · 长期记忆 ${esc(mem.facts || 0)} 条
          · Outbox ${esc(mem.outbox || 0)} · 审批 ${esc(mem.approvals || 0)}</div>
        <div class="desc">AI 多级缓存：${cache.hit ? '命中 ' + esc(cache.level) : '未命中'}，
          命中率 ${pct(cache.hit_rate || (mem.cache && mem.cache.hit_rate) || 0)}</div>
      </div>
      ${(r.warnings || []).length ? `<div class="info-card"><div class="desc" style="color:var(--amber)">
        降级提示：${r.warnings.map(esc).join('；')}</div></div>` : ''}`;
  }

  /* ----------------------- 业务数据 ----------------------- */
  function renderBusiness() {
    const a = (S.business && S.business.analytics) || {};
    $('#business-stats').innerHTML = [
      statCard('商品数', a.products || 0, 'SP-API / 离线数据集', 'layers'),
      statCard('在售 Listing', a.listings || 0, '已发布文案', 'book'),
      statCard('订单数', a.orders || 0, '累计销量 ' + (a.units_sold || 0), 'chart'),
      statCard('销售额', '$' + num(a.revenue, 2), '近 30 日汇总', 'pulse'),
      statCard('广告 ACoS', pct(a.acos), '花费 $' + num(a.ad_spend, 2), 'chart'),
      statCard('FBA 可用库存', a.fba_available || 0, '在途 ' + (a.fba_inbound || 0), 'layers'),
    ].join('');
    const products = S.products || [];
    $('#product-count').textContent = products.length + ' 个';
    $('#sync-source').textContent = S.business && S.business.sp_api_configured ? 'SP-API 已连接' : '离线数据集';
    $('#product-table').innerHTML = products.length
      ? `<thead><tr><th>ASIN</th><th>品牌</th><th>标题</th><th>评分</th><th>Review</th><th>价格</th><th>BSR</th><th>来源</th></tr></thead>
         <tbody>${products.map(p => `<tr><td>${esc(p.asin)}</td><td>${esc(p.brand)}</td><td>${esc(short(p.title, 42))}</td>
           <td>${num(p.rating, 1)}</td><td>${p.review_count || 0}</td><td>$${num(p.price, 2)}</td>
           <td>#${p.bsr_rank || '-'}</td><td>${esc(short(p.source, 18))}</td></tr>`).join('')}</tbody>`
      : `<tbody><tr><td>${empty('点击上方按钮同步商品数据')}</td></tr></tbody>`;
  }

  async function loadBusiness() {
    S.business = await safeApi('/analytics', () => ({ analytics: {}, sp_api_configured: false }));
    const products = await safeApi('/business-data/products?limit=20', () => ({ items: [] }));
    S.products = products.items || [];
    renderBusiness();
  }

  async function syncBusiness(entity) {
    try {
      const r = await api(`/data/sync/${entity}`, { method: 'POST', body: '{}' });
      toast(`${entity} 同步完成：${r.synced} 条（${r.source}）`);
      await loadBusiness();
    } catch (e) {
      toast('同步失败：' + e.message, true);
    }
  }

  /* ----------------------- Listing 工坊 ----------------------- */
  function renderApprovals() {
    const items = (S.approvals || []).filter(a => a.status === 'pending');
    $('#approval-count').textContent = items.length + ' 待审';
    $('#approval-list').innerHTML = items.length ? items.map(a => {
      const p = a.payload || {};
      return `<div class="approval-item">
        <div><b>${esc(a.subject || '人工审批')}</b> <span class="tag">${esc(a.approval_id)}</span></div>
        <small>${esc(short(p.title || p.query || p.draft_answer || '', 90))}</small>
        <div class="approval-actions">
          <button data-approval="${esc(a.approval_id)}" data-decision="approve">通过并恢复</button>
          <button data-approval="${esc(a.approval_id)}" data-decision="reject">驳回</button>
        </div>
      </div>`;
    }).join('') : empty('暂无待审项');
  }

  function renderListing() {
    const r = S.listing;
    const c = (r && r.compliance) || {};
    $('#listing-risk').textContent = r ? (c.risk_level || '已扫描') : '未扫描';
    $('#listing-model').textContent = r ? short(r.model || 'LLM', 24) : 'LLM';
    if (!r) {
      $('#listing-result').innerHTML = empty('填写商品信息后点击「生成 Listing」，这里展示模型输出、证据引用与合规扫描结果');
      return;
    }
    $('#listing-result').innerHTML = `<div class="listing-result">
      <div><div class="card-head"><h3>商品标题</h3><span class="tag">${esc((r.title || '').length)} 字符</span></div>
        <div class="listing-title">${esc(r.title || '')}</div></div>
      <div><div class="card-head"><h3>五点描述</h3><span class="tag">${(r.bullets || []).length} 点</span></div>
        <ol class="listing-bullets">${(r.bullets || []).map(b => `<li>${esc(b)}</li>`).join('')}</ol></div>
      <div class="listing-meta">
        <span class="tag">Search Terms：${esc(short(r.search_terms || '', 80))}</span>
        <span class="tag">命中禁词 ${(c.hits || []).length}</span>
        <span class="tag">合规通过率 ${pct(c.pass_rate)}</span>
        <span class="tag">引用 ${(r.citations || []).join(' ')}</span>
        <span class="tag">${esc(r.model || '')}</span>
      </div>
      ${(r.warnings || []).map(w => `<div class="tag">${esc(w)}</div>`).join('')}
    </div>`;
  }

  async function loadApprovals() {
    S.approvals = await safeApi('/approvals', () => ({ items: [] })).then(d => d.items || []);
    renderApprovals();
  }

  async function generateListing() {
    const payload = {
      query: $('#listing-query').value.trim(),
      product_hint: $('#listing-asin').value.trim(),
      tone: $('#listing-tone').value,
      target_audience: $('#listing-audience').value.trim(),
    };
    if (!payload.query && !payload.product_hint) { toast('请填写商品描述或 ASIN', true); return; }
    const btn = $('#listing-generate');
    const original = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = icon('spark') + '生成中…';
    try {
      S.listing = await api('/listings/generate', { method: 'POST', body: JSON.stringify(payload) });
      renderListing();
      await loadApprovals();
      toast('Listing 已生成并完成合规扫描');
      $('#listing-result').scrollIntoView({ behavior: 'smooth', block: 'center' });
    } catch (e) {
      toast('生成失败：' + (e.message || '请确认后端服务已启动'), true);
    } finally {
      btn.disabled = false;
      btn.innerHTML = original;
    }
  }

  async function decideApproval(id, approved) {
    try {
      const r = await api(`/approvals/${encodeURIComponent(id)}/decide`, {
        method: 'POST', body: JSON.stringify({ approved, decided_by: 'operator', note: '' }),
      });
      await loadApprovals();
      toast(approved ? '审批通过，流程已恢复' : '已驳回');
      if (r.answer) { S.listing = { ...(S.listing || {}), warnings: [r.answer] }; renderListing(); }
    } catch (e) {
      toast('审批失败：' + e.message, true);
    }
  }

  /* ----------------------- 知识底座 ----------------------- */
  function renderKnowledge() {
    const k = S.knowledge || (S.boot && S.boot.knowledge) || {};
    const docs = k.docs || [];
    const cols = (S.boot && S.boot.knowledge && S.boot.knowledge.collections) || {};
    $('#kb-stats').innerHTML = [
      statCard('知识文档', docs.length || k.total || 0, '平台规则 / SOP / 案例库', 'book'),
      statCard('知识集合', Object.keys(cols).length, '按意图约束检索入口', 'layers'),
      statCard('图谱关系', (k.graph_edges || []).length || (S.boot && S.boot.knowledge && S.boot.knowledge.graph_edges) || 0, 'Neo4j · GraphRAG 实体扩展', 'link'),
      statCard('向量版本', 'v' + (k.vector_version || (S.boot && S.boot.knowledge && S.boot.knowledge.vector_version) || 1), '支持 Badcase 正负例热更新', 'database'),
    ].join('');
    const intents = (S.boot && S.boot.intents) || [];
    $('#intent-filters').innerHTML = `<button class="filter-chip${S.intentFilter ? '' : ' active'}" data-intent="">全部意图</button>` +
      intents.map(i => `<button class="filter-chip${S.intentFilter === i.intent ? ' active' : ''}" data-intent="${esc(i.intent)}">${esc(i.label)}</button>`).join('');
    $('#pipeline').innerHTML = [
      ['问题简化 / 子查询分解', '去除停用词，长问题按连接词与多意图拆解'],
      ['HyDE 假设文档', '生成假设性 SOP 答复，扩展语义召回面'],
      ['GraphRAG 实体扩展', 'Neo4j 二跳邻居扩展业务实体，回连知识文档'],
      ['多路召回', 'Milvus dense/sparse + BM25 + 图谱通道并行检索'],
      ['RRF 融合', 'Σ 1/(k+rank)，消除通道量纲差异'],
      ['BGE-Reranker 精排 + 裁剪', 'query-doc 交叉特征精排，按 token 预算裁剪上下文'],
    ].map((p, i) => `<div class="pipe-row"><span class="pipe-idx">${i + 1}</span>
      <div><b>${esc(p[0])}</b><small>${esc(p[1])}</small></div></div>`).join('');
    const edges = k.graph_edges || [];
    const nodes = [...new Set(edges.flatMap(e => [e.source, e.target]))].slice(0, 22);
    $('#graph-view').innerHTML = nodes.map((n, i) =>
      `<span class="graph-node${i < 4 ? ' core' : ''}">${esc(n)}</span>`).join('') ||
      `<span class="graph-node core">GraphRAG</span>`;
    const q = S.kbQuery.trim().toLowerCase();
    const filtered = docs.filter(d =>
      (!S.intentFilter || d.intent === S.intentFilter) &&
      (!q || (d.title + d.content + (d.tags || []).join('')).toLowerCase().includes(q)));
    $('#doc-count').textContent = filtered.length + ' 篇';
    $('#doc-grid').innerHTML = filtered.map(d =>
      `<div class="doc-card"><div class="doc-top"><h4>${esc(d.title)}</h4><span class="doc-id">${esc(d.doc_id)}</span></div>
        <p>${esc(d.content)}</p><div class="doc-tags">${(d.tags || []).map(t => `<span>${esc(t)}</span>`).join('')}</div>
        <div class="doc-foot"><span>${esc(d.source)} · ${esc(d.updated_at || '')}</span>
        <span>+${esc(d.positive_feedback || 0)} / −${esc(d.negative_feedback || 0)}</span></div></div>`).join('') || empty('没有匹配的知识文档');
  }

  /* ----------------------- Agent 编排 ----------------------- */
  function renderAgents() {
    const a = S.agentView || {};
    const agents = a.agents || (S.boot.agents || []);
    const harness = a.harness || (S.boot.harness || []);
    const tools = a.tools || (S.boot.tools || []);
    const icons = ['cpu', 'link', 'shield', 'database', 'refresh'];
    $('#agent-stats').innerHTML = [
      statCard('专业 Agent', agents.length, '履约 / 仓 / 风控 / 客服 / 结算', 'agents'),
      statCard('注册工具', tools.length, 'Function Calling 统一审计', 'cpu'),
      statCard('Loop 上限', (a.loop && a.loop.max_loops) || 3, 'Reflection 补充检索与失败降级', 'refresh'),
      statCard('状态检查点', (a.checkpoints || []).length, '任务状态机 / 断点续跑', 'layers'),
    ].join('');
    $('#harness-grid').innerHTML = harness.map((h, i) =>
      `<div class="harness-card"><div class="hicon">${icon(icons[i % icons.length])}</div>
       <b>${esc(h.label)}</b><small>${esc(h.desc)}</small></div>`).join('');
    const phases = (a.loop && a.loop.phases) || ['PLAN','ROUTE','ACT','OBSERVE','REFLECT','SYNTHESIZE'];
    $('#loop-flow').innerHTML = phases.map((p, i) =>
      `<div class="loop-step"><i>${esc(p)}</i><small>${esc(['任务规划','动态路由','工具执行','回执观测','反馈反思','结论汇总'][i] || '')}</small></div>` +
      (i < phases.length - 1 ? '<span class="loop-arrow">›</span>' : '')).join('') +
      `<div class="loop-note">${icon('shield')} ${esc((a.loop && a.loop.degradation) || '工具异常 → Agent 降级 → 协调 Agent 保守汇总')}
       　　环境约束：集合白名单 ${esc(((a.environment || {}).allowed_collections || []).join('、') || '-')} ·
       每步工具调用上限 ${esc((a.environment || {}).max_tool_calls_per_step || 4)}</div>`;
    $('#tool-count').textContent = tools.length + ' 个工具';
    $('#tool-list').innerHTML = tools.map(t =>
      `<div class="tool-item">${icon('cpu')}<b>${esc(t.name)}</b><small>${esc(t.description)}</small></div>`).join('');
    $('#agent-grid').innerHTML = agents.map(x =>
      `<div class="agent-card" style="--accent:${esc(x.color || 'var(--primary)')}"><h4>${esc(x.label)}</h4>
       <p>${esc(x.desc || x.description || '')}</p><div class="tools">${(x.tools || []).map(t =>
        `<span>${esc(t)}</span>`).join('')}</div></div>`).join('');
  }

  /* ----------------------- 评估闭环 ----------------------- */
  function renderEvaluation() {
    const e = S.evaluation || {};
    const report = S.report || (e.reports && e.reports[0]) || {};
    const agg = report.aggregates || {};
    const thresholds = (e.thresholds) || report.thresholds || {};
    const samples = e.samples || [];
    const badcases = e.badcases || [];
    $('#eval-stats').innerHTML = [
      statCard('回归通过率', pct(agg.pass_rate || 0), report.passed ? '<em>门禁通过</em>' : '待回归', 'check'),
      statCard('Recall@K', num(agg.recall_at_k, 2), '门禁 ≥ ' + num(thresholds.recall_at_k, 2), 'chart'),
      statCard('Faithfulness', num(agg.faithfulness, 2), '门禁 ≥ ' + num(thresholds.faithfulness, 2), 'shield'),
      statCard('Badcase 池', badcases.length, 'LoRA 训练集 ' + (e.training_items || []).length + ' 条', 'refresh'),
    ].join('');
    $('#eval-verdict').textContent = report.passed ? 'CI/CD 门禁通过' : (report.report_id ? '需优化' : '待运行');
    const items = [
      ['Recall@K', agg.recall_at_k, thresholds.recall_at_k],
      ['MRR', agg.mrr, thresholds.mrr],
      ['Answer Relevance', agg.answer_relevance, thresholds.answer_relevance],
      ['Faithfulness', agg.faithfulness, thresholds.faithfulness],
      ['1 − Noise Rate', 1 - (agg.noise_rate || 0), 1 - (thresholds.noise_rate || 0)],
      ['Judge Score', agg.judge_score, 0.65],
    ];
    $('#eval-chart').innerHTML = items.map(([label, v, gate]) =>
      `<div class="eval-item"><div class="ev-top"><span>${esc(label)} <small style="color:var(--muted)">门禁 ${num(gate, 2)}</small></span>
       <b style="color:${(v || 0) >= gate ? 'var(--green)' : 'var(--amber)'}">${num(v, 3)}</b></div>
       <div class="bar"><i style="width:${Math.min(100, (v || 0) * 100)}%;background:${(v || 0) >= gate ? 'linear-gradient(90deg,var(--cyan),var(--primary))' : 'var(--amber)'}"></i></div></div>`).join('') +
      `<div class="loop-note">P95 延迟 ${num(agg.latency_p95_ms, 0)} ms · 基线提升 Recall ${esc(report.baseline_delta ? report.baseline_delta.recall_at_k : 0)} /
       Faithfulness ${esc(report.baseline_delta ? report.baseline_delta.faithfulness : 0)}</div>`;
    $('#feedback-flow').innerHTML = [
      ['用户负反馈 / 纠偏 / 人工修正', '来自工作台点赞点踩与客服工单'],
      ['周期标注', '标注标准答案、期望文档与意图标签'],
      ['回流训练集与评测集', 'Qwen3-32B LoRA 指令样本 + 回归样本'],
      ['检索正负例与重排迭代', 'Milvus 向量热更新、BGE-Reranker 样本增强'],
      ['CI/CD 回归门禁', '大模型 Judge + 六维指标，未达标阻断发布'],
    ].map((f, i) => `<div class="flow-step"><span class="flow-num">${i + 1}</span><div><b>${esc(f[0])}</b>
      <small>${esc(f[1])}</small></div></div>` + (i < 4 ? '<div class="flow-line"></div>' : '')).join('');
    $('#eval-sample-count').textContent = (report.cases || samples).length + ' 条';
    const cases = report.cases || [];
    $('#eval-table').innerHTML = cases.length
      ? `<thead><tr><th>样本</th><th>查询</th><th>Recall</th><th>Faith.</th><th>Judge</th><th>结果</th></tr></thead><tbody>` +
        cases.map(c => `<tr><td>${esc(c.sample_id)}</td><td>${esc(short(c.query, 22))}</td>
          <td>${num(c.recall_at_k, 2)}</td><td>${num(c.faithfulness, 2)}</td><td>${num(c.judge_score, 2)}</td>
          <td class="${c.passed ? 'pill-ok' : 'pill-bad'}">${c.passed ? '通过' : '复核'}</td></tr>`).join('') + '</tbody>'
      : `<thead><tr><th>样本</th><th>查询</th><th>意图</th><th>期望文档</th></tr></thead><tbody>` +
        samples.map(s => `<tr><td>${esc(s.sample_id)}</td><td>${esc(short(s.query, 24))}</td>
          <td>${esc(s.intent)}</td><td>${esc((s.expected_doc_ids || []).join(', '))}</td></tr>`).join('') + '</tbody>';
    $('#badcase-count').textContent = badcases.length + ' 条';
    $('#badcase-list').innerHTML = badcases.slice(0, 8).map(b =>
      `<div class="badcase-item"><b>${esc(short(b.query, 32))}</b>
       <p>${esc(b.feedback_type)} · ${esc(b.status)} · 期望文档 ${esc((b.expected_doc_ids || []).join(', ') || '-')}</p></div>`).join('') || empty('暂无 Badcase，欢迎在工作台提交反馈');
  }
  async function runRegression() {
    const btn = $('#run-regression');
    btn.disabled = true; btn.style.opacity = '.6';
    toast('正在运行全量回归评测…');
    let res;
    if (S.mode === 'live') {
      try { res = await api('/evaluations/run', { method: 'POST' }); }
      catch (e) { res = DEMO.regression(); toast('回归接口不可用，使用演示结果', true); }
    } else res = DEMO.regression();
    S.report = res.report;
    if (!S.evaluation) S.evaluation = S.mode === 'live' ? DEMO.evaluations() : DEMO.evaluations();
    S.evaluation.thresholds = res.report.thresholds;
    renderEvaluation();
    toast(res.report.passed ? '回归通过：六维指标均达门禁' : '回归存在未达标指标，请查看明细', !res.report.passed);
    btn.disabled = false; btn.style.opacity = '';
  }

  /* ----------------------- 可观测 ----------------------- */
  function lineChart(series) {
    const vals = (series && series.length ? series : [0, 0, 0]).map(Number);
    const w = 540, h = 190, pad = 26;
    const max = Math.max.apply(null, vals.concat([1])) * 1.2;
    const pts = vals.map((v, i) => [
      pad + i * (w - 2 * pad) / Math.max(1, vals.length - 1),
      h - pad - (v / max) * (h - 2 * pad),
    ]);
    const line = pts.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
    const area = `M${pts[0][0]},${h - pad} L` + line.replace(/ /g, ' L') + ` L${pts[pts.length - 1][0]},${h - pad} Z`;
    return `<svg class="chart-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <defs><linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#4f46e5" stop-opacity=".28"/><stop offset="100%" stop-color="#4f46e5" stop-opacity="0"/>
      </linearGradient></defs>
      ${[0.25, 0.5, 0.75].map(p => `<line x1="${pad}" y1="${pad + p * (h - 2 * pad)}" x2="${w - pad}" y2="${pad + p * (h - 2 * pad)}" stroke="var(--border)" stroke-dasharray="4 5"/>`).join('')}
      <path d="${area}" fill="url(#areaGrad)"/>
      <polyline points="${line}" fill="none" stroke="var(--primary)" stroke-width="2.4" stroke-linejoin="round"/>
      ${pts.map(p => `<circle cx="${p[0]}" cy="${p[1]}" r="2.6" fill="var(--surface)" stroke="var(--primary)" stroke-width="1.8"/>`).join('')}
      <text x="${pad}" y="14" fill="var(--muted)" font-size="10">${Math.round(max)} ms</text>
      <text x="${pad}" y="${h - 6}" fill="var(--muted)" font-size="10">最近 ${vals.length} 次请求</text>
    </svg>`;
  }
  function renderObservability() {
    const d = S.dashboard || {};
    const m = d.metrics || {};
    const mem = d.memory || {};
    const bm = d.business_metrics || {};
    $('#obs-stats').innerHTML = [
      statCard('请求总数', m.request_total || 0, 'AI 编排链路调用', 'pulse'),
      statCard('合规通过率', pct(bm.compliance_pass_rate || 0), 'Listing 扫描业务指标', 'shield'),
      statCard('文案采用率', pct(bm.listing_adoption_rate || bm.feedback_adoption_rate || 0), '人工反馈回流闭环', 'check'),
      statCard('P95 延迟', num(m.latency_p95_ms, 0) + ' ms', '平均 ' + num(m.latency_avg_ms, 0) + ' ms', 'clock'),
      statCard('Token 消耗', (m.token_total || 0).toLocaleString(), '上下文裁剪控制成本', 'database'),
    ].join('');
    $('#latency-chart').innerHTML = lineChart(m.latency_series || []);
    const comp = m.component_latency || {};
    const entries = Object.keys(comp).map(k => ({ k, v: comp[k].avg_ms })).sort((a, b) => b.v - a.v);
    const maxV = Math.max.apply(null, entries.map(e => e.v).concat([1]));
    $('#component-chart').innerHTML = `<div class="metric-list">${entries.map(e =>
      `<div class="metric-row"><span class="label">${esc(e.k)}</span>
       <span class="bar"><i style="width:${(e.v / maxV) * 100}%"></i></span>
       <span class="value">${num(e.v, 0)}</span></div>`).join('') || empty('暂无组件耗时')}</div>
      <div class="loop-note">OpenTelemetry 埋点采集各阶段耗时、成功率与 Token 消耗，导出至 Prometheus / Langfuse / LangSmith。</div>`;
    const spans = (d.trace && d.trace.spans) || [];
    const maxS = Math.max.apply(null, spans.map(s => s.duration_ms).concat([1]));
    $('#trace-count').textContent = spans.length + ' spans · ' + esc((d.trace || {}).trace_id || '-');
    $('#span-list').innerHTML = spans.slice(-16).map(s =>
      `<div class="span-row"><span class="sname">${esc(s.name)} <small style="color:var(--muted)">${esc(s.service)}</small></span>
       <span class="span-bar"><i style="left:${Math.min(60, (s.duration_ms / maxS) * 30)}%;width:${Math.max(6, (s.duration_ms / maxS) * 70)}%"></i></span>
       <span class="sval">${num(s.duration_ms, 1)}ms</span></div>`).join('') || empty('暂无 Trace，先在工作台发起一次问答');
    $('#alert-list').innerHTML = (d.alerts || []).map(a =>
      `<div class="alert-item${a.fired ? ' fired' : ''}"><span class="dot"></span>
       <span>${esc(a.description)}</span><small>${esc(a.metric)} ${esc(a.comparator)} ${esc(a.threshold)} · 当前 ${esc(a.current)}</small></div>`).join('') +
      `<div class="alert-item"><span class="dot" style="background:var(--primary)"></span>
       <span>DFA 敏感词 ${esc((d.guardrail || {}).dfa_words || 0)} 条 · 注入模式 ${esc((d.guardrail || {}).injection_patterns || 0)} 条</span>
       <small>${esc(((d.guardrail || {}).exporters || []).join(' / '))}</small></div>
       <div class="loop-note">记忆：会话 ${esc(mem.sessions || 0)} · 任务 ${esc(mem.tasks || 0)} · 长期事实 ${esc(mem.facts || 0)}
       · Outbox ${esc(mem.outbox || 0)} · 幂等键 ${esc(mem.idempotency_keys || 0)} · 缓存命中率 ${pct((mem.cache || {}).hit_rate || 0)}</div>`;
    $('#prom-text').textContent = d.prometheus || '# 暂无指标';
  }

  /* ----------------------- 视图与事件 ----------------------- */
  function switchView(name) {
    S.view = name;
    $$('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
    $$('#nav .nav-item').forEach(b => b.classList.toggle('active', b.dataset.view === name));
    $('#view-title').textContent = VIEW_TITLE[name];
    if (name === 'listing') { renderListing(); loadApprovals(); }
    if (name === 'business') loadBusiness();
    if (name === 'knowledge' && S.knowledge) renderKnowledge();
    if (name === 'agents' && S.agentView) renderAgents();
    if (name === 'evaluation' && S.evaluation) renderEvaluation();
    if (name === 'observability' && S.dashboard) renderObservability();
  }
  async function loadAux() {
    const tasks = [
      safeApi('/dashboard', () => DEMO.dashboard()).then(v => { S.dashboard = v; if (S.view === 'observability') renderObservability(); }),
      safeApi('/agents', () => DEMO.agents()).then(v => { S.agentView = v; if (S.view === 'agents') renderAgents(); }),
      safeApi('/knowledge', () => DEMO.knowledge()).then(v => { S.knowledge = v; if (S.view === 'knowledge') renderKnowledge(); }),
      safeApi('/evaluations', () => DEMO.evaluations()).then(v => { S.evaluation = v; if (S.view === 'evaluation') renderEvaluation(); }),
      safeApi('/approvals', () => ({ items: [] })).then(v => { S.approvals = v.items || []; }),
      safeApi('/analytics', () => ({ analytics: {}, sp_api_configured: false })).then(v => { S.business = v; }),
      safeApi('/business-data/products?limit=20', () => ({ items: [] })).then(v => { S.products = v.items || []; }),
    ];
    await Promise.all(tasks);
    renderListing(); renderApprovals(); renderBusiness();
    renderKnowledge(); renderAgents(); renderEvaluation(); renderObservability();
  }
  function bindEvents() {
    $('#nav').addEventListener('click', e => {
      const btn = e.target.closest('.nav-item'); if (btn) switchView(btn.dataset.view);
    });
    $('#insight-tabs').addEventListener('click', e => {
      const t = e.target.closest('.tab'); if (!t) return;
      S.tab = t.dataset.tab; renderInsight(S.last);
    });
    $('#send-btn').addEventListener('click', () => {
      const input = $('#query-input'); const v = input.value; input.value = ''; sendMessage(v);
    });
    $('#query-input').addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault(); const v = e.target.value; e.target.value = ''; sendMessage(v);
      }
    });
    document.body.addEventListener('click', e => {
      const ex = e.target.closest('[data-example]');
      if (ex) {
        const q = (S.boot.examples || [])[Number(ex.dataset.example)];
        if (q) { $('#query-input').value = q; $('#query-input').focus(); }
      }
    });
    $('#messages').addEventListener('click', e => {
      const btn = e.target.closest('[data-action]'); if (!btn) return;
      submitFeedback(Number(btn.dataset.index), btn.dataset.action === 'up');
    });
    $('#session-list').addEventListener('click', e => {
      const item = e.target.closest('[data-session]'); if (!item) return;
      S.sessionId = item.dataset.session; S.messages = []; S.last = null;
      renderMessages(); renderSessions(); renderInsight(null); toast('已切换会话');
    });
    $('#new-session').addEventListener('click', () => {
      S.sessionId = ''; S.messages = []; S.last = null;
      renderMessages(); renderSessions(); $('#insight-body').innerHTML = empty('发起一次问答后，这里会展示完整执行轨迹');
      toast('已新建会话');
    });
    $('#theme-toggle').addEventListener('click', () => {
      S.theme = S.theme === 'light' ? 'dark' : 'light';
      document.documentElement.dataset.theme = S.theme;
      localStorage.setItem('aiops-theme', S.theme);
      $('#theme-toggle span').textContent = S.theme === 'light' ? '切换深色主题' : '切换浅色主题';
    });
    $('#global-search').addEventListener('keydown', e => {
      if (e.key === 'Enter') {
        S.kbQuery = e.target.value; $('#kb-search').value = S.kbQuery;
        switchView('knowledge'); renderKnowledge();
      }
    });
    $('#kb-search').addEventListener('input', e => { S.kbQuery = e.target.value; renderKnowledge(); });
    $('#intent-filters').addEventListener('click', e => {
      const b = e.target.closest('[data-intent]'); if (!b) return;
      S.intentFilter = b.dataset.intent; renderKnowledge();
    });
    $('#listing-generate').addEventListener('click', generateListing);
    $('#refresh-business').addEventListener('click', loadBusiness);
    document.body.addEventListener('click', e => {
      const btn = e.target.closest('[data-sync]'); if (btn) syncBusiness(btn.dataset.sync);
    });
    $('#approval-list').addEventListener('click', e => {
      const btn = e.target.closest('[data-approval]'); if (!btn) return;
      decideApproval(btn.dataset.approval, btn.dataset.decision === 'approve');
    });
    $('#run-regression').addEventListener('click', runRegression);
    $('#refresh-dashboard').addEventListener('click', async () => {
      S.dashboard = await safeApi('/dashboard', () => DEMO.dashboard());
      renderObservability(); toast('监控指标已刷新');
    });
    $('#refresh-agents').addEventListener('click', async () => {
      S.agentView = await safeApi('/agents', () => DEMO.agents());
      renderAgents(); toast('Agent 状态已刷新');
    });
  }
  async function init() {
    S.theme = localStorage.getItem('aiops-theme') || 'light';
    document.documentElement.dataset.theme = S.theme;
    if (S.theme === 'dark') $('#theme-toggle span').textContent = '切换浅色主题';
    bindEvents();
    renderSessions(); renderMessages();
    $('#insight-body').innerHTML = empty('发起一次问答后，这里会展示完整执行轨迹');
    try {
      S.boot = await api('/bootstrap');
      setMode('live');
    } catch (e) {
      S.boot = DEMO.bootstrap();
      setMode('demo');
      toast('后端未启动，已进入离线演示模式', true);
    }
    renderQuick(); renderWelcome(); renderMessages();
    await loadAux();
  }
  document.addEventListener('DOMContentLoaded', init);
})();
