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
    toolsOpen: false,
    traceOpen: false,
    traceLines: [],
    activeMatter: 0,
    sideOpen: false,
    quickOpen: false,
    quickQuery: '',
    railOpen: typeof window !== 'undefined' && window.innerWidth ? window.innerWidth > 860 : true,
    activeSource: null,
    notice: ''
  };
  LC.pinThread = true;   // 첫 렌더와 새 메시지 후에는 스레드를 맨 아래로

  /* ---------- 헬퍼 ---------- */

  LC.esc = t => String(t == null ? '' : t).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  LC.pct = n => Math.round(n * 100) + '%';

  const CODE_ERRORS = {
    document_rejected: '파일 형식과 실제 내용이 일치하지 않아 업로드를 거부했습니다.',
    payload_too_large: '파일 또는 요청 크기가 허용 한도를 초과했습니다.',
    daily_ai_quota_exceeded: '오늘 사용할 수 있는 AI 요청 한도를 모두 사용했습니다.',
    workspace_storage_limit: '이 브라우저에 저장할 수 있는 대화 한도에 도달했습니다. 불필요한 상담을 삭제한 뒤 다시 시도해 주세요.',
    rate_limit_exceeded: '요청이 너무 많거나 다른 작업이 진행 중입니다. 잠시 후 다시 시도해 주세요.',
    service_busy: '요청이 너무 많거나 다른 작업이 진행 중입니다. 잠시 후 다시 시도해 주세요.',
    request_forbidden: '보안 세션이 만료되었거나 허용되지 않은 요청입니다. 페이지를 새로고침한 뒤 다시 시도해 주세요.',
    duplicate_request: '이미 처리 중인 요청입니다. 잠시 후 다시 시도해 주세요.',
    isolated_parser_unavailable: '문서 분석 또는 법률 답변 서비스를 현재 사용할 수 없습니다.'
  };
  const STATUS_ERRORS = {
    422: CODE_ERRORS.document_rejected,
    413: CODE_ERRORS.payload_too_large,
    429: CODE_ERRORS.rate_limit_exceeded,
    403: CODE_ERRORS.request_forbidden,
    409: CODE_ERRORS.duplicate_request,
    503: CODE_ERRORS.isolated_parser_unavailable
  };
  LC.errorText = function (status, code, fallback) {
    if (code && CODE_ERRORS[code]) return CODE_ERRORS[code];
    if (typeof code === 'string' && /[가-힣]/.test(code)) return code;
    if (status && STATUS_ERRORS[status]) return STATUS_ERRORS[status];
    return fallback || '요청을 처리하지 못했습니다.';
  };
  LC.notify = function (msg) { LC.S.notice = msg || ''; LC.render(); };

  let csrfPromise;
  LC.secureFetch = async function (url, options = {}) {
    if (!csrfPromise) {
      csrfPromise = fetch('/get_initial_state', { credentials: 'same-origin', cache: 'no-store' })
        .then(async response => {
          if (!response.ok) throw new Error('세션을 확인하지 못했습니다.');
          const state = await response.json();
          if (!state.csrf_token) throw new Error('세션을 확인하지 못했습니다.');
          return state.csrf_token;
        }).catch(error => { csrfPromise = null; throw error; });
    }
    const send = async () => {
      const headers = new Headers(options.headers || {});
      headers.set('X-CSRF-Token', await csrfPromise);
      return fetch(url, { ...options, headers, credentials: 'same-origin', cache: 'no-store' });
    };
    const response = await send();
    if (response.status !== 403) return response;
    csrfPromise = null;
    return send();
  };

  LC.bar = score =>
    '<span class="lc-meter"><span class="lc-meter-fill" style="width:' + LC.pct(score) + '"></span></span>';

  LC.relevanceTier = function (score) {
    const n = Number(score);
    const pct = LC.pct(n);
    if (n >= 0.80) return { label: '높은 관련도', cls: 'is-high', pct };
    if (n >= 0.50) return { label: '관련 근거', cls: 'is-mid', pct };
    return { label: '참고 근거', cls: 'is-low', pct };
  };

  LC.relevanceBadge = function (score) {
    const t = LC.relevanceTier(score);
    return `<span class="lc-rel ${t.cls}" title="검색 관련도 ${LC.esc(t.pct)}">${LC.bar(score)}<span>${LC.esc(t.label)}</span></span>`;
  };

  LC.cleanExcerpt = function (quote, title) {
    const raw = String(quote == null ? '' : quote).trim();
    if (!raw) return { text: '', roleBadge: null };
    const lines = raw.split('\n');
    let line0 = lines[0];
    let roleBadge = null;
    const roleMatch = line0.match(/\s*\[역할:\s*([^\]]+)\]\s*$/);
    if (roleMatch) {
      const rawRole = roleMatch[1].trim();
      line0 = line0.slice(0, roleMatch.index).trim();
      if (/법원\s*판단|기관·법원\s*판단/.test(rawRole)) roleBadge = { label: '법원 판단', tone: 'ok' };
      else if (/법리/.test(rawRole)) roleBadge = { label: '관련 법리', tone: 'accent' };
      else if (!/미상|미확인/.test(rawRole)) roleBadge = { label: rawRole, tone: 'muted' };
    }
    const norm = s => String(s || '').replace(/[\s\-·]+/g, '');
    const nt = norm(title);
    const headerLike = Boolean(roleMatch) || (nt.length >= 4 && norm(line0).startsWith(nt));
    const body = lines.slice(1).join('\n').trim();
    const text = (lines.length > 1 && headerLike && body)
      ? body
      : [line0, ...lines.slice(1)].filter((l, idx) => idx > 0 || l.trim()).join('\n').trim();
    return { text, roleBadge };
  };

  /* 선형 SVG 아이콘 — 이모지 대신 사용 */
  const ICONS = {
    plus:   '<path d="M12 5v14M5 12h14"/>',
    send:   '<path d="M12 19V5M5 12l7-7 7 7"/>',
    check:  '<path d="M5 12l4 4L19 6"/>',
    alert:  '<path d="M12 9v4M12 17h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    doc:    '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
    upload: '<path d="M12 16V4M6 10l6-6 6 6"/><path d="M4 20h16"/>',
    stop:   '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    panel:  '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>',
    copy:   '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    arrow:  '<path d="M5 12h14M13 6l6 6-6 6"/>',
    shield: '<path d="M12 3l7 3v5c0 5-3.5 8.5-7 10-3.5-1.5-7-5-7-10V6l7-3z"/><path d="M9.5 12l1.8 1.8 3.7-3.8"/>',
    menu:   '<path d="M4 6h16M4 12h16M4 18h16"/>',
    trash:  '<path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/>'
  };
  LC.icon = (name, size, color) =>
    '<svg width="' + (size || 14) + '" height="' + (size || 14) + '" viewBox="0 0 24 24" fill="none" stroke="' + (color || 'currentColor') +
    '" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="flex:none;display:block">' + (ICONS[name] || '') + '</svg>';

  LC.pageHeader = (title, note) => `
<div class="lc-col" style="gap:5px">
  <div class="lc-page-title">${LC.esc(title)}</div>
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

  LC.matterList = (opts) => {
    const o = opts || {};
    if (!LC.MATTERS.length) return '';
    return `
<div class="lc-col" style="gap:4px">
  <div class="lc-label" style="padding:0 8px 4px">상담</div>
  ${LC.MATTERS.map((c, i) => `
  <div class="lc-matter${LC.S.activeMatter === i ? ' is-active' : ''}">
    <button type="button" class="lc-matter-main" data-act="pickMatter" data-key="${i}">
      <div class="lc-row" style="gap:7px;min-width:0">
        <span class="lc-dot" style="background:${c.live ? a : '#d5d0c7'}"></span>
        <span class="lc-trunc" style="font-size:13px;font-weight:${LC.S.activeMatter === i ? '600' : '500'}">${LC.esc(c.title)}</span>
      </div>
      <div class="lc-row" style="gap:6px;padding-left:14px;font-size:11px;color:var(--ink-4)"><span>${LC.esc(c.kind)}</span><span>·</span><span>${LC.esc(c.when)}</span></div>
    </button>
    ${o.allowDelete && c.live ? `<button type="button" class="lc-matter-del" data-act="deleteCase" title="이 상담 삭제" aria-label="이 상담 삭제">${LC.icon('trash', 13)}</button>` : ''}
  </div>`).join('')}
</div>`;
  };


  /* ---------- 셸 ---------- */

  function topBar(){
    const onCases = LC.page && LC.page.id === '판례 검색';
    return `
<header class="lc-topbar">
  <button type="button" class="lc-menu-btn" data-act="toggleSide" aria-label="메뉴 열기" aria-expanded="${LC.S.sideOpen ? 'true' : 'false'}">${LC.icon('menu', 16)}</button>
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
  ${onCases ? '' : `<button type="button" class="lc-ksearch" data-act="openQuick">
    ${LC.icon('search', 13, '#99a0a8')}
    <span class="lc-trunc">사건, 법령, 판례, 자료 검색</span>
    <span class="lc-kbd">⌘K</span>
  </button>`}
  <div class="lc-top-right">
    <div class="lc-row" style="gap:6px">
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
        <div class="lc-between" style="gap:8px">
          <span class="lc-row" style="gap:6px;font-size:13px;font-weight:600;color:var(--ink)">${LC.icon('shield', 15, a)} 근거 패널</span>
          <button class="lc-link lc-btn-muted" data-act="toggleRail">닫기</button>
        </div>
        <div style="font-size:12.5px;line-height:1.65;color:var(--ink-3)">답변에 인용된 법령·판례와 내 문서가 여기에 번호와 함께 표시됩니다.</div>
        <div class="lc-col" style="gap:6px;padding-top:4px;border-top:1px solid var(--border-sub);font-size:11.5px;color:var(--ink-3)">
          <div class="lc-row" style="gap:6px">${LC.icon('check', 12, '#2e7d47')} 답변 전 조문·사건번호 대조 검증</div>
          <div class="lc-row" style="gap:6px">${LC.icon('check', 12, '#2e7d47')} 인용 번호 클릭 시 근거 원문 하이라이트</div>
          <div class="lc-row" style="gap:6px">${LC.icon('doc', 12, a)} 내 문서 ${LC.DOCS.length}건 연결됨</div>
        </div>
      </div>
    </div>`;
    return `
<aside class="lc-rail${LC.S.railOpen ? '' : ' is-closed'}">
  <div class="lc-col" style="gap:0;height:100%;min-height:0">
    ${list.length ? `
    <div class="lc-col" style="flex:none;padding:16px 20px 0;gap:12px">
      <div class="lc-between" style="align-items:baseline">
        <span style="font-size:13px;font-weight:600">왜 이렇게 답했나요</span>
        <span class="lc-row">
          <span style="font-size:11px;color:var(--ink-4)">근거 ${LC.SOURCES.length}건</span>
          <button class="lc-link lc-btn-muted" data-act="toggleRail">닫기</button>
        </span>
      </div>
      ${kinds.length > 2 ? `
      <div class="lc-tabs">
        ${kinds.map(k => `<button type="button" class="lc-tab${tab === k ? ' is-on' : ''}" data-act="railTab" data-key="${LC.esc(k)}">${LC.esc(k)}</button>`).join('')}
      </div>` : ''}
    </div>

    <div id="knowledgeSources" class="lc-col" style="flex:1;min-height:0;overflow-y:auto;padding:14px 16px;gap:9px">
      ${list.map(s => {
        const ex = LC.cleanExcerpt(s.quote, s.title);
        return `
      <div class="lc-src-card${LC.S.activeSource === s.id ? ' is-active' : ''}" data-source-id="${LC.esc(s.id)}">
        <div class="lc-between">
          <span class="lc-row" style="gap:6px;min-width:0">
            <span class="lc-src-num">[${LC.esc(s.id)}]</span>
            <span class="lc-label" style="letter-spacing:.12em">${LC.esc(s.kind)}</span>
            ${ex.roleBadge ? `<span class="lc-role-pill is-${ex.roleBadge.tone}">${LC.esc(ex.roleBadge.label)}</span>` : ''}
          </span>
          ${s.score == null ? '' : LC.relevanceBadge(s.score)}
        </div>
        <div style="font-size:var(--fs-sm);font-weight:600;line-height:1.5">${LC.esc(s.title)}</div>
        <div class="lc-clamp" style="font-size:var(--fs-sm);line-height:1.7;color:var(--ink-3);white-space:pre-wrap;-webkit-line-clamp:6">${LC.esc(ex.text)}</div>
        <div style="display:flex;gap:10px;padding-top:2px">
          <button class="lc-link lc-btn-link" data-act="viewSource" data-key="${LC.esc(s.id)}">${s.kind === '내 문서' ? '원문 보기' : '전문 보기'}</button>
        </div>
      </div>`;
      }).join('')}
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
      ? (r.cited ? `${LC.esc(r.before)}<mark id="readerCited">${LC.esc(r.cited)}</mark>${LC.esc(r.after)}` : LC.esc((r.before || '') + (r.after || '')))
      : `<span style="color:var(--ink-4)">${LC.esc(r.state === 'loading' ? '전문을 불러오는 중입니다' : r.error)}</span>`;
    const footText = r.isFullOwnDoc
      ? '추출·색인된 원문 전체입니다. OCR 오탈자가 없는지 확인해 주세요.'
      : r.isOwnDoc
        ? '올리신 자료에서 답변이 참고한 대목입니다.'
        : '노란색으로 표시한 부분이 답변이 인용한 곳입니다.';
    return `
<div class="lc-modal-bg" data-act="closeReader">
  <div class="lc-modal" data-act="readerBody" role="dialog" aria-modal="true" aria-label="${LC.esc(r.title)}">
    <div class="lc-between lc-modal-head">
      <div class="lc-col" style="gap:5px;min-width:0">
        <span class="lc-label">${LC.esc(r.kind)}</span>
        <span style="font-family:var(--font-serif);font-size:16.5px;font-weight:700;line-height:1.5">${LC.esc(r.title)}</span>
      </div>
      <div class="lc-row" style="flex:none;gap:14px">
        ${r.state === 'ready' ? (r.isFullOwnDoc ? '' : r.isOwnDoc ? `<a class="lc-link" href="documents.html" style="font-size:12px">사건 자료 관리</a>` : `<button class="lc-link lc-btn-link" data-act="readerJump" style="font-size:12px">인용한 부분으로</button>`) : ''}
        <button class="lc-link lc-btn-muted" data-act="closeReader" style="font-size:12px;color:var(--ink-3)">닫기</button>
      </div>
    </div>
    <div id="readerText">${body}</div>
    <div class="lc-modal-foot">${footText}</div>
  </div>
</div>`;
  };

  LC.openDocumentPreview = async function (name) {
    if (!name) return;
    const reader = LC.S.reader = { title: name, kind: '내 문서', state: 'loading', isOwnDoc: true, isFullOwnDoc: true };
    LC.render();
    try {
      const r = await fetch('/knowledge_base/source?source=' + encodeURIComponent(name));
      const res = await r.json().catch(() => ({}));
      if (!r.ok || !res.ok) throw new Error((res && res.error) === 'not_found' ? '저장된 자료 본문을 찾지 못했습니다.' : '자료 본문을 불러오지 못했습니다.');
      Object.assign(reader, { state: 'ready', before: res.text || '', cited: '', after: '' });
    } catch (err) {
      console.error('Document preview error:', err);
      Object.assign(reader, { state: 'error', error: err.message || '자료 본문을 불러오지 못했습니다.' });
    }
    if (LC.S.reader !== reader) return;
    LC.render();
  };

  function quickResultsHtml(raw) {
    const q = String(raw || '').trim();
    const ql = q.toLowerCase();
    const matters = (LC.MATTERS || []).filter(m => !ql || String(m.title || '').toLowerCase().includes(ql)).slice(0, 5);
    const docs = (LC.DOCS || []).filter(d => d.state === '색인 완료' && (!ql || String(d.name || '').toLowerCase().includes(ql))).slice(0, 5);
    return `
      ${q ? `<button type="button" class="lc-quick-item" data-act="goCaseSearch" data-key="${LC.esc(q)}"><span class="lc-row">${LC.icon('search', 14, a)} <span>판례 검색에서 <strong>"${LC.esc(q)}"</strong> 검색</span></span><span class="lc-meta">Enter</span></button>` : `<a class="lc-quick-item" href="cases.html"><span class="lc-row">${LC.icon('search', 14, a)} <span>판례 검색 화면으로 이동</span></span><span class="lc-meta">탭 전환</span></a>`}
      ${matters.length ? `<div class="lc-label" style="padding:8px 10px 2px">상담</div>${matters.map((m, idx) => {
        const realIdx = LC.MATTERS.indexOf(m);
        return `<button type="button" class="lc-quick-item" data-act="${LC.page && LC.page.id === '상담' ? 'pickMatter' : 'jumpMatter'}" data-key="${realIdx >= 0 ? realIdx : idx}"><span class="lc-trunc" style="font-size:13px">${LC.esc(m.title)}</span><span class="lc-meta">${LC.esc(m.when)}</span></button>`;
      }).join('')}` : ''}
      ${docs.length ? `<div class="lc-label" style="padding:8px 10px 2px">사건 자료</div>${docs.map(d => `<button type="button" class="lc-quick-item" data-act="previewDocName" data-key="${LC.esc(d.name)}"><span class="lc-trunc" style="font-size:13px">${LC.esc(d.name)}</span><span class="lc-meta">${d.chunks} 청크</span></button>`).join('')}` : ''}`;
  }

  LC.quickModal = () => {
    if (!LC.S.quickOpen) return '';
    return `
<div class="lc-modal-bg" data-act="closeQuick">
  <div class="lc-modal lc-quick-modal" data-act="quickBody" role="dialog" aria-modal="true" aria-label="빠른 이동 및 검색">
    <div class="lc-searchbar" style="margin:14px 16px 8px">
      ${LC.icon('search', 15, '#99a0a8')}
      <input id="quickSearchInput" value="${LC.esc(LC.S.quickQuery)}" placeholder="상담 제목, 사건 자료 이름, 판례 검색어 입력..." style="flex:1;min-width:0;border:0;background:transparent;font-size:var(--fs-body);color:var(--ink);outline:none">
      <button type="button" class="lc-link lc-btn-muted" data-act="closeQuick" style="font-size:11.5px">닫기</button>
    </div>
    <div id="quickResults" class="lc-col" style="gap:2px;padding:4px 12px 14px;overflow-y:auto">${quickResultsHtml(LC.S.quickQuery)}</div>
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
<button class="lc-link lc-between lc-btn-muted" data-act="toggleTrace" style="font-size:10px;letter-spacing:.16em">
  <span>처리 과정</span><span>${LC.S.traceOpen ? '−' : '+'}</span>
</button>
${LC.S.traceOpen ? `
<div id="thoughtsLog" class="lc-col" style="gap:5px;max-height:124px;overflow-y:auto;padding:11px 13px;border-radius:10px;background:var(--surface-sub);border:1px solid var(--border-sub)">
  ${(LC.S.traceLines.length ? LC.S.traceLines : LC.TRACE_FALLBACK).map(l => `<div class="lc-log-line">${LC.esc(l)}</div>`).join('')}
</div>` : ''}`;

  /* ---------- 렌더 ---------- */

  LC.render = function () {
    const app = document.getElementById('app');
    const keep = (document.getElementById('thread') || {}).scrollTop;
    const keepSources = (document.getElementById('knowledgeSources') || {}).scrollTop;
    const keepReader = (document.getElementById('readerText') || {}).scrollTop;
    const active = document.activeElement;
    const focusInfo = active ? {
      id: active.id || '',
      act: active.dataset && active.dataset.act ? active.dataset.act : '',
      key: active.dataset && active.dataset.key != null ? String(active.dataset.key) : '',
      selStart: typeof active.selectionStart === 'number' ? active.selectionStart : null,
      selEnd: typeof active.selectionEnd === 'number' ? active.selectionEnd : null,
    } : null;

    app.innerHTML = `
<div class="lc-app" data-scale="${LC.esc(LC.S.scale)}" style="--accent:${a}">
  ${topBar()}
  ${LC.S.notice ? `<div class="lc-toast" role="alert"><span>${LC.esc(LC.S.notice)}</span><button type="button" class="lc-toast-close" data-act="dismissNotice" aria-label="알림 닫기">×</button></div>` : ''}
  <div class="lc-grid">
    ${LC.S.sideOpen ? '<div class="lc-side-backdrop" data-act="closeSide"></div>' : ''}
    <aside class="lc-side${LC.S.sideOpen ? ' is-open' : ''}">
      ${LC.page.side ? LC.page.side() : ''}
    </aside>
    <main class="lc-main">
      ${LC.page.main()}
    </main>
    ${LC.page.rail ? (LC.page.rail() || '') : ''}
  </div>
${LC.reader()}${LC.quickModal()}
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
    if (focusInfo && !LC.S.quickOpen && !LC.S.reader) {
      let nextFocus = focusInfo.id ? document.getElementById(focusInfo.id) : null;
      if (!nextFocus && focusInfo.act && typeof document.querySelector === 'function') {
        const candidates = document.querySelectorAll ? document.querySelectorAll('[data-act="' + focusInfo.act + '"]') : [];
        for (let i = 0; i < candidates.length; i++) {
          const item = candidates[i];
          if ((item.dataset && item.dataset.key != null ? String(item.dataset.key) : '') === focusInfo.key) {
            nextFocus = item;
            break;
          }
        }
      }
      if (nextFocus && typeof nextFocus.focus === 'function') {
        nextFocus.focus();
        if (focusInfo.selStart !== null && typeof nextFocus.setSelectionRange === 'function') {
          nextFocus.setSelectionRange(focusInfo.selStart, focusInfo.selEnd);
        }
      }
    }
  };

  /* ---------- 공통 동작 ---------- */

  const SHELL_ACTS = {
    scale: k => { LC.S.scale = k; localStorage.setItem('lc.scale', k); },
    dismissNotice: () => { LC.S.notice = ''; },
    toggleSide: () => { LC.S.sideOpen = !LC.S.sideOpen; },
    closeSide: () => { LC.S.sideOpen = false; },
    openQuick: () => {
      LC.S.quickOpen = true;
      LC.S.sideOpen = false;
      setTimeout(() => { const el = document.getElementById('quickSearchInput'); if (el) el.focus(); }, 0);
    },
    closeQuick: () => { LC.S.quickOpen = false; },
    quickBody: () => false,
    goCaseSearch: k => {
      LC.S.quickOpen = false;
      const q = String(k || LC.S.quickQuery || '').trim();
      location.href = q ? 'cases.html?q=' + encodeURIComponent(q) : 'cases.html';
      return false;
    },
    jumpMatter: k => {
      LC.S.quickOpen = false;
      const c = LC.MATTERS[Number(k)];
      if (!c) return false;
      LC.secureFetch('/conversations/select', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: c.id }),
      }).catch(() => {}).then(() => { location.href = 'chatbot.html'; });
      return false;
    },
    previewDocName: k => {
      LC.S.quickOpen = false;
      LC.openDocumentPreview(k);
      return false;
    },
    toggleTools: () => { LC.S.toolsOpen = !LC.S.toolsOpen; },
    toggleTrace: () => { LC.S.traceOpen = !LC.S.traceOpen; },
    toggleRail: () => { LC.S.railOpen = !LC.S.railOpen; },
    pickMatter: k => { LC.S.activeMatter = Number(k); LC.S.sideOpen = false; LC.S.quickOpen = false; },
    refreshKb: () => { LC.fetchKnowledgeBaseStatus(); return false; },
    clearKb: () => { LC.clearKnowledgeBase(); return false; },
    viewSource: k => {
      const s = LC.SOURCES.find(x => x.id === k);
      if (s) LC.openSource(s);
      return false;
    },
    closeReader: () => { LC.S.reader = null; },
    readerJump: () => { LC.readerJump = true; },
    readerBody: () => false   // 창 안을 눌러도 닫히지 않는다
  };
  document.addEventListener('input', e => {
    if (e.target && e.target.id === 'quickSearchInput') {
      LC.S.quickQuery = e.target.value;
      const box = document.getElementById('quickResults');
      if (box) box.innerHTML = quickResultsHtml(LC.S.quickQuery);
    }
  });
  document.addEventListener('keydown', e => {
    if (e.target && e.target.id === 'quickSearchInput' && e.key === 'Enter') {
      e.preventDefault();
      SHELL_ACTS.goCaseSearch(e.target.value);
      return;
    }
    if (e.key === 'Escape') {
      if (LC.S.quickOpen) { LC.S.quickOpen = false; LC.render(); return; }
      if (LC.S.reader) { LC.S.reader = null; LC.render(); return; }
      if (LC.S.sideOpen) { LC.S.sideOpen = false; LC.render(); return; }
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (LC.page && LC.page.id === '판례 검색') {
        const box = document.getElementById('caseQuery');
        if (box) box.focus();
      } else {
        SHELL_ACTS.openQuick();
        LC.render();
      }
    }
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

  /* 서버의 지식베이스 목록을 LC.DOCS 로 반영. 아직 처리 중이거나 실패한 업로드는 그대로 둔다 */
  LC.syncDocs = function (sources) {
    const transient = (LC.DOCS || []).filter(
      d => (d.state === '처리 중' || d.state === '처리 실패') && !sources.some(s => s.source === d.name)
    );
    LC.DOCS = sources.map(s => ({ name: s.source, kind: LC.docKind(s.source), chunks: s.chunk_count || 0, state: '색인 완료' })).concat(transient);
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
      const r = await LC.secureFetch('/knowledge_base/clear', { method: 'POST' });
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
    if (d.state === '처리 실패') { LC.DOCS.splice(idx, 1); LC.render(); return; }
    if (!confirm('"' + d.name + '" 자료와 색인을 지식베이스에서 삭제할까요?')) return;
    try {
      const r = await LC.secureFetch('/knowledge_base/source', {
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
    const r = await LC.secureFetch('/knowledge_base/search', {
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
    fd.append('analysis_mode', 'index_only');
    fd.append('add_to_knowledge_base', 'true');

    LC.secureFetch('/process_document_ocr', { method: 'POST', body: fd })
      .then(async r => {
        const res = await r.json().catch(() => ({}));
        return { okHttp: r.ok, status: r.status, res };
      })
      .then(({ okHttp, status, res }) => {
        const kb = (res && res.knowledge_base) || {};
        const ok = okHttp && res && !res.error && kb.ok !== false;
        const entry = LC.DOCS.find(d => d.name === file.name && d.state === '처리 중') || LC.DOCS[LC.DOCS.length - 1];
        entry.state = ok ? '색인 완료' : '처리 실패';
        entry.chunks = kb.chunk_count || 0;
        if (ok) {
          LC.S.notice = '';
        } else {
          const msg = LC.errorText(status, (res && res.error) || kb.message, '자료를 처리하지 못했습니다.');
          entry.error = msg;
          LC.S.notice = file.name + ': ' + msg;
          console.error('Upload failed:', entry.error);
        }
        LC.render();
        LC.fetchKnowledgeBaseStatus();
        if (onDone) onDone(res);
      })
      .catch(err => {
        console.error('Upload error:', err);
        const msg = '자료 업로드 중 네트워크 오류가 발생했습니다.';
        const entry = LC.DOCS.find(d => d.name === file.name && d.state === '처리 중');
        if (entry) { entry.state = '처리 실패'; entry.error = msg; }
        LC.S.notice = file.name + ': ' + msg;
        LC.render();
      });
  };


})();
