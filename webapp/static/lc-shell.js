/* 법률 상담 데스크 — 공통 셸
   상단 바, 탭 스트립, 3열 골격, 글자 크기, 공통 스타일 헬퍼, 서버 호출.
   각 페이지는 LC.definePage({ id, side(), main(), rail(), acts, init }) 로 자기 화면만 정의합니다. */

window.LC = window.LC || {};

(function () {
  const a = LC.ACCENT;

  /* ---------- 공통 상태 ---------- */

  LC.S = {
    scale: localStorage.getItem('lc.scale') || '보통',
    chunkLabel: '지식베이스 확인 중',
    traceOpen: false,
    traceLines: [],
    activeMatter: 0,
    railOpen: typeof window !== 'undefined' && window.innerWidth ? window.innerWidth > 860 : true,
    activeSource: null
  };
  LC.pinThread = true;   // 첫 렌더와 새 메시지 후에는 스레드를 맨 아래로

  /* ---------- 헬퍼 ---------- */

  LC.esc = t => String(t == null ? '' : t).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  LC.pct = n => Math.round(n * 100) + '%';

  LC.pill = on =>
    'flex:none;white-space:nowrap;padding:3px 9px;border-radius:999px;border:1px solid ' + (on ? a : '#e6e2da') +
    ';background:' + (on ? '#eaf1f7' : '#fff') + ';color:' + (on ? a : '#6e757e') + ';font-size:11px;cursor:pointer';

  LC.chip = on =>
    'display:flex;align-items:center;gap:8px;width:100%;text-align:left;padding:8px 10px;border-radius:9px;border:0;background:' +
    (on ? '#eaf1f7' : 'transparent') + ';color:' + (on ? a : '#3b4048') + ';font-size:12.5px;font-weight:' + (on ? '600' : '400') + ';cursor:pointer';

  LC.bar = score =>
    '<span class="lc-meter"><span class="lc-meter-fill" style="width:' + LC.pct(score) + '"></span></span>';

  /* 선형 SVG 아이콘 — 이모지 대신 사용 */
  const ICONS = {
    plus:   '<path d="M12 5v14M5 12h14"/>',
    send:   '<path d="M12 19V5M5 12l7-7 7 7"/>',
    mic:    '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    check:  '<path d="M5 12l4 4L19 6"/>',
    alert:  '<path d="M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    up:     '<path d="M7 11l5-5 5 5M12 6v13"/>',
    down:   '<path d="M17 13l-5 5-5-5M12 18V5"/>',
    doc:    '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
    book:   '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    upload: '<path d="M12 16V4M6 10l6-6 6 6"/><path d="M4 20h16"/>',
    print:  '<path d="M6 9V3h12v6M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="7"/>',
    chart:  '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    stop:   '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    panel:  '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>',
    copy:   '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    arrow:  '<path d="M5 12h14M13 6l6 6-6 6"/>',
    shield: '<path d="M12 3l7 3v5c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-3z"/><path d="M9.5 12l1.8 1.8 3.7-3.8"/>'
  };
  LC.icon = (name, size, color) =>
    '<svg width="' + (size || 14) + '" height="' + (size || 14) + '" viewBox="0 0 24 24" fill="none" stroke="' + (color || 'currentColor') +
    '" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="flex:none;display:block">' + (ICONS[name] || '') + '</svg>';

  LC.sectionLabel = t => '<div style="font-size:10px;font-weight:600;letter-spacing:.14em;color:#99a0a8">' + LC.esc(t) + '</div>';

  LC.pageHeader = (title, note) => `
<div style="display:flex;flex-direction:column;gap:5px">
  <div style="font-family:var(--font-serif);font-size:21px;font-weight:700;letter-spacing:-.02em">${LC.esc(title)}</div>
  <div style="font-size:13px;color:var(--ink-3)">${LC.esc(note)}</div>
</div>`;

  /* ---------- 사이드바 공통 블록 ---------- */

  /* 서버의 상담 상태(/get_initial_state)를 사이드바 목록으로. 아직 질문이 없는 열린 상담은
     서버 목록에 없으므로 맨 위에 넣는다. 서버 시각은 UTC다 */
  LC.consultations = (st, openTitle) => {
    const when = started => {
      const d = new Date(String(started).replace(' ', 'T') + 'Z');
      return isNaN(d) || d.toDateString() === new Date().toDateString() ? '오늘' : `${d.getMonth() + 1}월 ${d.getDate()}일`;
    };
    const list = (st.conversations || []).map(c => ({ id: c.id, title: c.title, kind: '상담', when: when(c.started), live: c.id === st.conversation }));
    if (!list.some(c => c.live)) list.unshift({ id: st.conversation, title: openTitle || '새 상담', kind: '상담', when: '오늘', live: true });
    return list;
  };

  LC.matterList = () => !LC.MATTERS.length ? '' : `
<div style="display:flex;flex-direction:column;gap:4px">
  <div style="padding:0 8px 4px">${LC.sectionLabel('상담')}</div>
  ${LC.MATTERS.map((c, i) => `
  <button class="lc-matter${LC.S.activeMatter === i ? ' is-active' : ''}" data-act="pickMatter" data-key="${i}">
    <div style="display:flex;align-items:center;gap:7px;min-width:0">
      <span style="width:7px;height:7px;flex:none;border-radius:50%;background:${c.live ? a : '#d5d0c7'};display:inline-block"></span>
      <span style="font-size:13px;font-weight:${LC.S.activeMatter === i ? '600' : '500'};overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${LC.esc(c.title)}</span>
    </div>
    <div style="display:flex;gap:6px;padding-left:14px;font-size:11px;color:var(--ink-4)"><span>${LC.esc(c.kind)}</span><span>·</span><span>${LC.esc(c.when)}</span></div>
  </button>`).join('')}
</div>`;


  /* ---------- 셸 ---------- */

  function topBar(){
    return `
<header class="lc-topbar">
  <div class="lc-brand">
    <span class="lc-crest">法</span>
    <span class="lc-brand-name">법률 상담 데스크</span>
    <span class="lc-beta">BETA</span>
  </div>
  <nav class="lc-nav" aria-label="주요 메뉴">
    ${LC.TABS.map(t => {
      const on = t.label === LC.page.id;
      return on
        ? `<span class="lc-nav-item is-active" aria-current="page">${LC.esc(t.label)}</span>`
        : `<a class="lc-nav-item" href="${t.href}">${LC.esc(t.label)}</a>`;
    }).join('')}
  </nav>
  <a class="lc-ksearch" href="cases.html">
    ${LC.icon('search', 13, '#99a0a8')}
    <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">사건, 법령, 판례 검색</span>
    <span class="lc-kbd">⌘K</span>
  </a>
  <div class="lc-top-right">
    <div style="display:flex;align-items:center;gap:6px">
      <span style="font-size:11px;color:var(--ink-4)">글자</span>
      <div class="lc-seg">
        ${['작게','보통','크게'].map(k => `<button class="lc-seg-btn${LC.S.scale === k ? ' is-on' : ''}" data-act="scale" data-key="${k}">${k}</button>`).join('')}
      </div>
    </div>
    ${LC.page && LC.page.rail ? `<button class="lc-outline lc-rail-btn${LC.S.railOpen ? ' is-on' : ''}" data-act="toggleRail">${LC.icon('panel', 13)} ${LC.SOURCES.length ? `근거 ${LC.SOURCES.length}건` : '근거 패널'}</button>` : ''}
  </div>
</header>`;
  }

  /* ---------- 우측 근거 패널 (여러 페이지가 공유) ---------- */

  LC.evidenceRail = (opts) => {
    const o = opts || {};
    const kinds = ['전체'].concat([...new Set(LC.SOURCES.map(x => x.kind))]);
    const tab = kinds.includes(o.tab) ? o.tab : '전체';
    const list = LC.SOURCES.filter(x => tab === '전체' || x.kind === tab);
    const emptyReady = `
    <div style="flex:1;overflow-y:auto">
      <div class="lc-rail-empty">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
          <span style="display:flex;align-items:center;gap:6px;font-size:13px;font-weight:600;color:var(--ink)">${LC.icon('shield', 15, a)} 근거 패널</span>
          <button class="lc-link" data-act="toggleRail" style="border:0;background:transparent;padding:0;font-size:11px;color:var(--ink-4);cursor:pointer">닫기</button>
        </div>
        <div style="font-size:12.5px;line-height:1.65;color:var(--ink-3)">답변에 인용된 법령·판례와 내 문서가 여기에 번호와 함께 표시됩니다.</div>
        <div style="display:flex;flex-direction:column;gap:6px;padding-top:4px;border-top:1px solid var(--border-sub);font-size:11.5px;color:var(--ink-3)">
          <div style="display:flex;align-items:center;gap:6px">${LC.icon('check', 12, '#2e7d47')} 답변 전 조문·사건번호 대조 검증</div>
          <div style="display:flex;align-items:center;gap:6px">${LC.icon('check', 12, '#2e7d47')} 인용 번호 클릭 시 근거 원문 하이라이트</div>
          <div style="display:flex;align-items:center;gap:6px">${LC.icon('doc', 12, a)} 내 문서 ${LC.DOCS.length}건 연결됨</div>
        </div>
      </div>
    </div>`;
    return `
<aside class="lc-rail${LC.S.railOpen ? '' : ' is-closed'}">
  <div style="display:flex;flex-direction:column;height:100%;min-height:0">
    ${list.length ? `
    <div style="flex:none;padding:16px 20px 0;display:flex;flex-direction:column;gap:12px">
      <div style="display:flex;align-items:baseline;justify-content:space-between;gap:10px">
        <span style="font-size:13px;font-weight:600">왜 이렇게 답했나요</span>
        <span style="display:flex;align-items:center;gap:8px">
          <span style="font-size:11px;color:var(--ink-4)">근거 ${LC.SOURCES.length}건</span>
          <button class="lc-link" data-act="toggleRail" style="border:0;background:transparent;padding:0;font-size:11px;color:var(--ink-4);cursor:pointer">닫기</button>
        </span>
      </div>
      ${kinds.length > 2 ? `
      <div style="display:flex;gap:4px;border-bottom:1px solid var(--border-sub)">
        ${kinds.map(k => `<button class="lc-tab" data-act="railTab" data-key="${LC.esc(k)}" style="padding:8px 10px;border:0;border-bottom:2px solid ${tab === k ? a : 'transparent'};background:transparent;font-size:12px;font-weight:500;color:${tab === k ? 'var(--ink)' : 'var(--ink-4)'};cursor:pointer">${LC.esc(k)}</button>`).join('')}
      </div>` : ''}
    </div>

    <div id="knowledgeSources" style="flex:1;min-height:0;overflow-y:auto;padding:14px 16px;display:flex;flex-direction:column;gap:9px">
      ${list.map(s => `
      <div class="lc-src-card${LC.S.activeSource === s.id ? ' is-active' : ''}" data-source-id="${LC.esc(s.id)}">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px">
          <span style="display:flex;align-items:center;gap:6px">
            <span class="lc-src-num">[${LC.esc(s.id)}]</span>
            <span style="font-size:10px;font-weight:600;letter-spacing:.12em;color:var(--ink-4)">${LC.esc(s.kind)}</span>
          </span>
          ${s.score == null ? '' : `<span style="display:flex;align-items:center;gap:7px">
            ${LC.bar(s.score)}
            <span style="font-family:var(--font-mono);font-size:10.5px;color:${a}">${LC.pct(s.score)}</span>
          </span>`}
        </div>
        <div style="font-size:var(--fs-sm);font-weight:600;line-height:1.5">${LC.esc(s.title)}</div>
        <div style="font-size:var(--fs-sm);line-height:1.7;color:var(--ink-3);text-wrap:pretty;white-space:pre-wrap;display:-webkit-box;-webkit-line-clamp:6;-webkit-box-orient:vertical;overflow:hidden">${LC.esc(s.quote)}</div>
        <div style="display:flex;gap:10px;padding-top:2px">
          <button class="lc-link" data-act="viewSource" data-key="${LC.esc(s.id)}" style="background:transparent;border:0;padding:0;font-size:11.5px;font-weight:500;color:${a};cursor:pointer">${s.kind === '내 문서' ? '원문 보기' : '전문 보기'}</button>
        </div>
      </div>`).join('')}
    </div>` : emptyReady}

    ${o.footer || ''}
  </div>
</aside>`;
  };

  /* ---------- 근거 전문 읽기 창 ---------- */

  LC.reader = () => {
    const r = LC.S.reader;
    if (!r) return '';
    const body = r.state === 'ready'
      ? `${LC.esc(r.before)}<mark id="readerCited">${LC.esc(r.cited)}</mark>${LC.esc(r.after)}`
      : `<span style="color:var(--ink-4)">${LC.esc(r.state === 'loading' ? '전문을 불러오는 중입니다' : r.error)}</span>`;
    return `
<div class="lc-modal-bg" data-act="closeReader">
  <div class="lc-modal" data-act="readerBody" role="dialog" aria-modal="true" aria-label="${LC.esc(r.title)}">
    <div style="flex:none;display:flex;align-items:flex-start;justify-content:space-between;gap:16px;padding:18px 24px;border-bottom:1px solid var(--border)">
      <div style="display:flex;flex-direction:column;gap:5px;min-width:0">
        <span style="font-size:10px;font-weight:600;letter-spacing:.14em;color:var(--ink-4)">${LC.esc(r.kind)}</span>
        <span style="font-family:var(--font-serif);font-size:16.5px;font-weight:700;line-height:1.5">${LC.esc(r.title)}</span>
      </div>
      <div style="flex:none;display:flex;align-items:center;gap:14px">
        ${r.state === 'ready' ? (r.isOwnDoc ? `<a class="lc-link" href="documents.html" style="font-size:12px;color:${a}">사건 자료 관리</a>` : `<button class="lc-link" data-act="readerJump" style="background:transparent;border:0;padding:0;font-size:12px;color:${a};cursor:pointer">인용한 부분으로</button>`) : ''}
        <button class="lc-link" data-act="closeReader" style="background:transparent;border:0;padding:0;font-size:12px;color:var(--ink-3);cursor:pointer">닫기</button>
      </div>
    </div>
    <div id="readerText">${body}</div>
    <div style="flex:none;padding:10px 24px;border-top:1px solid var(--border-sub);font-size:11px;color:var(--ink-4)">${r.isOwnDoc ? '올리신 자료에서 답변이 참고한 대목입니다.' : '노란색으로 표시한 부분이 답변이 인용한 곳입니다.'}</div>
  </div>
</div>`;
  };

  LC.openSource = function (source) {
    if (!source) return;
    if (source.kind === '내 문서') {
      LC.S.reader = { title: source.title, kind: source.kind, state: 'ready', before: '', cited: source.quote || '', after: '', isOwnDoc: true };
      LC.render();
      return;
    }
    LC.openReader(source);
  };

  LC.openReader = async function (source) {
    const reader = LC.S.reader = { title: source.title, kind: source.kind, state: 'loading' };
    LC.render();
    try {
      const r = await fetch('/legal_source?chunk_id=' + encodeURIComponent(source.chunkId));
      const res = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(res.error || r.statusText);
      Object.assign(reader, { state: 'ready', before: res.before, cited: res.cited, after: res.after });
    } catch (err) {
      console.error('Legal source error:', err);
      Object.assign(reader, { state: 'error', error: err.message || '전문을 불러오지 못했습니다' });
    }
    if (LC.S.reader !== reader) return;   // 불러오는 동안 창을 닫았거나 다른 근거를 열었다
    LC.readerJump = true;
    LC.render();
  };

  LC.traceBlock = () => `
<button class="lc-link" data-act="toggleTrace" style="display:flex;align-items:center;justify-content:space-between;padding:0;border:0;background:transparent;font-size:10px;letter-spacing:.16em;color:#9aa0a5;cursor:pointer">
  <span>처리 과정</span><span>${LC.S.traceOpen ? '−' : '+'}</span>
</button>
${LC.S.traceOpen ? `
<div id="thoughtsLog" style="display:flex;flex-direction:column;gap:5px;max-height:124px;overflow-y:auto;padding:11px 13px;border-radius:10px;background:#faf9f6;border:1px solid #f0ede7">
  ${(LC.S.traceLines.length ? LC.S.traceLines : LC.TRACE_FALLBACK).map(l => `<div style="font-family:ui-monospace,Menlo,monospace;font-size:10.5px;line-height:1.65;color:#767d83">${LC.esc(l)}</div>`).join('')}
</div>` : ''}`;

  /* ---------- 렌더 ---------- */

  LC.render = function () {
    const app = document.getElementById('app');
    const keep = (document.getElementById('thread') || {}).scrollTop;
    const keepSources = (document.getElementById('knowledgeSources') || {}).scrollTop;
    const keepReader = (document.getElementById('readerText') || {}).scrollTop;

    app.innerHTML = `
<div class="lc-app" data-scale="${LC.esc(LC.S.scale)}" style="--accent:${a}">
  ${topBar()}
  <div class="lc-grid">
    <aside class="lc-side">
      ${LC.page.side ? LC.page.side() : ''}
    </aside>
    <main class="lc-main">
      ${LC.page.main()}
    </main>
    ${LC.page.rail ? (LC.page.rail() || '') : ''}
  </div>
${LC.reader()}
</div>`;

    const thread = document.getElementById('thread');
    if (thread) {
      thread.scrollTop = (LC.pinThread || keep == null) ? thread.scrollHeight : keep;
      LC.pinThread = false;
    }
    const sourcesEl = document.getElementById('knowledgeSources');
    if (sourcesEl) {
      if (keepSources != null) sourcesEl.scrollTop = keepSources;
      if (LC.focusSource) {
        const card = sourcesEl.querySelector('[data-source-id="' + LC.focusSource + '"]');
        if (card && card.scrollIntoView) card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        LC.focusSource = null;
      }
    }
    const readerText = document.getElementById('readerText');
    if (readerText) {
      const cited = document.getElementById('readerCited');
      if (LC.readerJump && cited) cited.scrollIntoView({ block: 'center' });
      else if (keepReader != null) readerText.scrollTop = keepReader;
      LC.readerJump = false;
    }
    if (LC.page.afterRender) LC.page.afterRender();
  };

  /* ---------- 공통 동작 ---------- */

  const SHELL_ACTS = {
    scale: k => { LC.S.scale = k; localStorage.setItem('lc.scale', k); },
    toggleTrace: () => { LC.S.traceOpen = !LC.S.traceOpen; },
    toggleRail: () => { LC.S.railOpen = !LC.S.railOpen; },
    pickMatter: k => { LC.S.activeMatter = Number(k); },
    refreshKb: () => { LC.fetchKnowledgeBaseStatus(); return false; },
    clearKb: () => { LC.clearKnowledgeBase(); return false; },
    print: () => { window.print(); return false; },
    viewSource: k => {
      const s = LC.SOURCES.find(x => x.id === k);
      if (s) LC.openSource(s);
      return false;
    },
    closeReader: () => { LC.S.reader = null; },
    readerJump: () => { LC.readerJump = true; },
    readerBody: () => false   // 창 안을 눌러도 닫히지 않는다
  };
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && LC.S.reader) { LC.S.reader = null; LC.render(); return; }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); location.href = 'cases.html'; }
  });

  LC.definePage = function (page) {
    LC.page = page;
    document.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-act]');
      if (!btn) return;
      const act = btn.dataset.act, key = btn.dataset.key;
      const fn = (page.acts && page.acts[act]) || SHELL_ACTS[act];
      if (!fn) return;
      if (fn(key) === false) return;
      LC.render();
    });
    document.addEventListener('DOMContentLoaded', () => {
      LC.render();
      if (page.init) page.init();
      LC.fetchKnowledgeBaseStatus();
    });
  };

  /* ---------- 서버 호출 ---------- */

  LC.docKind = name =>
    /\.(png|jpe?g)$/i.test(name) ? '이미지 · OCR'
    : /\.docx?$/i.test(name) ? '문서'
    : /\.txt$/i.test(name) ? '문서'
    : /판결|판례|선고/.test(name) ? '판례' : '계약서';

  /* 서버의 지식베이스 목록을 LC.DOCS 로 반영. 아직 처리 중인 업로드는 그대로 둔다 */
  LC.syncDocs = function (sources) {
    const pending = (LC.DOCS || []).filter(d => d.state === '처리 중' && !sources.some(s => s.source === d.name));
    LC.DOCS = sources.map(s => ({ name: s.source, kind: LC.docKind(s.source), chunks: s.chunk_count || 0, state: '색인 완료' })).concat(pending);
  };

  LC.fetchKnowledgeBaseStatus = async function () {
    try {
      const r = await fetch('/knowledge_base/status');
      if (!r.ok) throw new Error(r.statusText);
      const st = await r.json();
      const srcs = Array.isArray(st.sources) ? st.sources : [];
      LC.syncDocs(srcs);
      LC.S.chunkLabel = st.chunk_count
        ? st.chunk_count.toLocaleString() + ' 청크 · 자료 ' + srcs.length + '건'
        : '저장된 자료 없음';
      if (st.error) LC.S.chunkLabel = '상태 오류';
    } catch (err) {
      console.error('Knowledge base status error:', err);
      LC.S.chunkLabel = '지식베이스 확인 실패';
    }
    LC.render();
  };

  LC.clearKnowledgeBase = async function () {
    if (!confirm('지식베이스에 저장된 모든 자료를 삭제하시겠습니까?')) return;
    try {
      const r = await fetch('/knowledge_base/clear', { method: 'POST' });
      const res = await r.json().catch(() => ({}));
      if (!r.ok || !res.ok) throw new Error(res.message || r.statusText);
      LC.DOCS = [];
    } catch (err) {
      console.error('Knowledge base clear error:', err);
    }
    LC.fetchKnowledgeBaseStatus();
  };

  LC.removeDoc = async function (idx) {
    const d = LC.DOCS[idx];
    if (!d) return;
    if (!confirm('"' + d.name + '" 자료와 색인을 지식베이스에서 삭제할까요?')) return;
    try {
      const r = await fetch('/knowledge_base/source', {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source: d.name })
      });
      const res = await r.json().catch(() => ({}));
      if (!r.ok || !res.ok) throw new Error(res.message || r.statusText);
      LC.DOCS.splice(idx, 1);
    } catch (err) {
      console.error('Knowledge base source delete error:', err);
    }
    LC.fetchKnowledgeBaseStatus();
  };

  LC.searchKnowledgeBase = async function (query, k) {
    const r = await fetch('/knowledge_base/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query, k: k || 6 })
    });
    const res = await r.json().catch(() => ({}));
    if (!r.ok || !res.ok) throw new Error(res.error || r.statusText);
    return res.results || [];
  };


  /* 자료 업로드 — 사건 자료·상담 페이지가 공유 */
  LC.uploadFile = function (file, onDone) {
    const kind = /\.(png|jpe?g)$/i.test(file.name) ? '이미지 · OCR'
      : /\.docx?$/i.test(file.name) ? '문서' : '계약서';
    LC.DOCS = LC.DOCS.concat([{ name: file.name, kind: kind, chunks: 0, state: '처리 중' }]);
    LC.render();

    const fd = new FormData();
    fd.append('file', file);
    fd.append('analysis_mode', 'summary');
    fd.append('user_instructions', '');
    fd.append('question', '');
    fd.append('add_to_knowledge_base', 'true');

    fetch('/process_document_ocr', { method: 'POST', body: fd })
      .then(r => r.json().catch(() => ({})))
      .then(res => {
        const kb = (res && res.knowledge_base) || {};
        const ok = res && !res.error && kb.ok !== false;
        const entry = LC.DOCS.find(d => d.name === file.name && d.state === '처리 중') || LC.DOCS[LC.DOCS.length - 1];
        entry.state = ok ? '색인 완료' : '처리 실패';
        entry.chunks = kb.chunk_count || 0;
        if (!ok) console.error('Upload failed:', (res && res.error) || kb.message);
        LC.render();
        LC.fetchKnowledgeBaseStatus();
        if (onDone) onDone(res);
      })
      .catch(err => {
        console.error('Upload error:', err);
        const entry = LC.DOCS.find(d => d.name === file.name && d.state === '처리 중');
        if (entry) entry.state = '처리 실패';
        LC.render();
      });
  };


})();
