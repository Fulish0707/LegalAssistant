const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function fullHarness(opts) {
  const o = opts || {};
  const listeners = {};
  const elements = {};
  const storage = {};
  const streams = [];
  const headNodes = [];
  const location = { search: '', pathname: '/chatbot.html', href: 'http://local/chatbot.html' };

  const makeEl = (tag, id) => {
    const el = {
      tagName: String(tag || 'div').toUpperCase(),
      id: id || '',
      innerHTML: '',
      textContent: '',
      scrollTop: 0,
      scrollHeight: 100,
      clientHeight: 100,
      style: {},
      children: [],
      dataset: {},
      appendChild(child) { this.children.push(child); return child; },
      querySelector() { return null; },
      scrollIntoView() {},
      focus() {},
      setSelectionRange() {},
      closest() { return null; },
    };
    if (id) elements[id] = el;
    return el;
  };
  makeEl('div', 'app');

  function makeStreamController(signal) {
    const queue = [];
    let waiting = null;
    const ctrl = {
      aborted: false,
      closed: false,
      push(event) {
        const chunk = new TextEncoder().encode('data: ' + JSON.stringify(event) + '\n\n');
        if (waiting) { const resolve = waiting; waiting = null; resolve({ done: false, value: chunk }); }
        else queue.push({ done: false, value: chunk });
      },
      finish() {
        ctrl.closed = true;
        if (waiting) { const resolve = waiting; waiting = null; resolve({ done: true }); }
        else queue.push({ done: true });
      },
      read() {
        if (queue.length) return Promise.resolve(queue.shift());
        if (ctrl.closed || ctrl.aborted) return Promise.resolve({ done: true });
        return new Promise(resolve => { waiting = resolve; });
      },
    };
    if (signal) signal.addEventListener('abort', () => { ctrl.aborted = true; ctrl.finish(); });
    streams.push(ctrl);
    return { ok: true, body: { getReader: () => ctrl } };
  }

  const copied = [];
  const context = {
    console,
    URLSearchParams,
    Headers,
    AbortController,
    TextDecoder,
    TextEncoder,
    FormData: class { constructor() { this.fields = []; } append(k, v) { this.fields.push([k, v]); } },
    setTimeout,
    confirm: () => true,
    crypto: { randomUUID: () => 'req-1111111111111111' },
    navigator: { clipboard: { writeText: t => { copied.push(t); return Promise.resolve(); } } },
    localStorage: {
      getItem: k => (k in storage ? storage[k] : null),
      setItem: (k, v) => { storage[k] = String(v); },
    },
    sessionStorage: { getItem: () => null, setItem: () => {} },
    history: { replaceState: () => {} },
    location,
    headNodes,
    document: {
      activeElement: null,
      head: { appendChild(node) { headNodes.push(node); } },
      getElementById: id => elements[id] || null,
      createElement: tag => makeEl(tag),
      addEventListener(name, fn) {
        listeners[name] = listeners[name] || [];
        listeners[name].push(fn);
      },
    },
    fetch: (url, opts) => {
      if (url === '/chat/stream' || url === '/chat') return Promise.resolve(makeStreamController(opts && opts.signal));
      return Promise.resolve({
        ok: true,
        json: async () => ({ chat_history: [], conversations: [], sources: [], chunk_count: 0, csrf_token: 'csrf-test-token' }),
      });
    },
  };
  context.window = context;
  if (o.innerWidth) context.innerWidth = o.innerWidth;

  for (const file of ['lc-data.js', 'lc-shell.js', o.pageFile || 'lc-chat.js']) {
    vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../static', file), 'utf8'), context);
  }
  const emit = (name, event) => (listeners[name] || []).forEach(fn => fn(event));
  const click = (act, key) => {
    const target = { closest: sel => (sel === '[data-act]' ? { dataset: { act, key } } : null) };
    emit('click', { target });
  };
  emit('DOMContentLoaded', {});
  return { context, LC: context.LC, elements, streams, location, headNodes, copied, emit, click };
}

const settle = () => new Promise(resolve => setImmediate(resolve));

test('zero dead UI, unified topbar, scenario cards, and CSS-variable scaling in lc.css', () => {
  const h = fullHarness();
  const html = h.elements.app.innerHTML;
  const css = fs.readFileSync(path.join(__dirname, '../static/lc.css'), 'utf8');
  assert.doesNotMatch(html, /무료 이용/);
  assert.doesNotMatch(html, />김</);
  assert.doesNotMatch(html, /쉬운 말|법률 용어|말로 하기/);
  assert.doesNotMatch(html + css, /zoom:/);
  assert.doesNotMatch(html + css, /min-width:\s*1212px/);
  assert.match(html, /class="lc-topbar"[\s\S]*class="lc-nav"/);
  assert.match(html, /class="lc-starter-card"/);
  assert.match(html, /class="lc-rail-empty"/);
  assert.match(html, /class="lc-app" data-scale="보통"/);

  h.click('scale', '크게');
  assert.match(h.elements.app.innerHTML, /class="lc-app" data-scale="크게"/);
  assert.match(css, /\.lc-app\[data-scale="크게"\]/);
});

test('structured editorial brief formats sections, notices, copy button, and escapes HTML', async () => {
  const h = fullHarness();
  await settle();
  h.LC.SOURCES = [
    { id: '1', kind: '법령', title: '주택임대차보호법 제3조', quote: '대항력', score: 0.9, chunkId: 'c1' },
  ];
  h.click('prompt', '질문');
  h.emit('input', { target: { id: 'userInput', value: '질문입니다', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();

  const answerText = [
    '임대차보증금 반환을 청구할 수 있습니다[1]. <script>**alert(1)**</script>',
    '1. **보증금 반환 요구**: 서면 통지를 보냅니다[9].\n**닫히지 않은 표시는 그대로 둡니다.',
    '취할 수 있는 조치\n- **내용증명 발송**\n- 임차권등기명령 신청',
    '※ 기간·날짜·금액은 잘못 옮겨질 수 있습니다.',
    '※ 확인 필요: 민법 제999조은(는) 근거에서 확인되지 않았습니다.',
  ].join('\n\n');

  h.streams[0].push({
    type: 'final_response',
    chat_response: answerText,
    sources: [{ source: '주택임대차보호법 제3조', kind: '법령', quote: '대항력', score: 0.9, chunk_id: 'c1' }],
    questions: [],
  });
  h.streams[0].finish();
  await settle();

  const html = h.elements.app.innerHTML;
  assert.match(html, /class="lc-brief"/);
  assert.match(html, /class="lc-badge-ok"[^>]*>.*근거 1건 검증/);
  assert.match(html, /<div class="lc-lead">임대차보증금 반환을 청구할 수 있습니다/);
  assert.match(html, /&lt;script&gt;<strong>alert\(1\)<\/strong>&lt;\/script&gt;/);
  assert.doesNotMatch(html, /<script>/);
  assert.match(html, /<strong>보증금 반환 요구<\/strong>: 서면 통지를 보냅니다/);
  assert.match(html, /\*\*닫히지 않은 표시는 그대로 둡니다\./);
  assert.match(html, /<div class="lc-sec-h">취할 수 있는 조치<\/div><ul class="lc-list"><li><strong>내용증명 발송<\/strong><\/li>/);
  assert.match(html, /<div class="lc-notice">※ 기간·날짜·금액/);
  assert.match(html, /<div class="lc-notice lc-notice-warn">※ 확인 필요:/);
  assert.match(html, /<button type="button" class="lc-cite" data-act="cite" data-key="1"[^>]*>\[1\]<\/button>/);
  assert.match(html, /<span class="lc-cite-muted">\[9\]<\/span>/);
  assert.match(html, /class="lc-src-num">\[1\]<\/span>/);
  assert.match(html, /data-source-id="1"/);

  h.click('copy', '1');
  assert.equal(h.copied[0], answerText);
  assert.match(h.elements.app.innerHTML, /복사됨/);
});

test('clicking inline citation focuses rail first and opens reader on second click', async () => {
  const h = fullHarness();
  h.emit('input', { target: { id: 'userInput', value: '질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();

  h.streams[0].push({
    type: 'final_response',
    chat_response: '근거 확인[1].',
    sources: [{ source: '계약서.txt', kind: '내 문서', quote: '보증금 1억 원', score: 0.8 }],
    questions: [],
  });
  h.streams[0].finish();
  await settle();

  h.LC.S.railOpen = false;
  h.click('cite', '1');
  assert.equal(h.LC.S.railOpen, true);
  assert.equal(h.LC.S.activeSource, '1');
  assert.match(h.elements.app.innerHTML, /class="lc-src-card is-active" data-source-id="1"/);
  assert.equal(h.LC.S.reader, undefined);

  h.click('cite', '1');
  assert.equal(h.LC.S.reader.state, 'ready');
  assert.equal(h.LC.S.reader.isOwnDoc, true);
  assert.equal(h.LC.S.reader.cited, '보증금 1억 원');
  assert.equal(h.location.href, 'http://local/chatbot.html');
});

test('thought SSE updates statusText in place without full LC.render', async () => {
  const h = fullHarness();
  h.emit('input', { target: { id: 'userInput', value: '질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();

  const statusNode = { textContent: '질문 확인 중' };
  const logNode = { children: [], scrollTop: 0, scrollHeight: 50, appendChild(c) { this.children.push(c); } };
  const origGet = h.context.document.getElementById;
  h.context.document.getElementById = id => (id === 'statusText' ? statusNode : id === 'thoughtsLog' ? logNode : origGet(id));

  let renders = 0;
  const origRender = h.LC.render;
  h.LC.render = () => { renders += 1; return origRender(); };

  h.streams[0].push({ type: 'thought', content: '법령·판례 검색 중' });
  await settle();
  assert.equal(renders, 0);
  assert.equal(statusNode.textContent, '법령·판례 검색 중');
  assert.equal(logNode.children.length, 1);
  assert.equal(logNode.children[0].textContent, '법령·판례 검색 중');
});

test('stop action aborts stream, clears thinking, and appends stopped message', async () => {
  const h = fullHarness();
  h.emit('input', { target: { id: 'userInput', value: '질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();

  assert.match(h.elements.app.innerHTML, /data-act="stop"/);
  h.click('stop');
  assert.equal(h.streams[0].aborted, true);
  assert.match(h.elements.app.innerHTML, /답변 생성을 중단했습니다\./);
  assert.doesNotMatch(h.elements.app.innerHTML, /id="statusText"/);
});

test('viewSource opens own-document excerpt in modal without leaving chat', async () => {
  const h = fullHarness();
  h.LC.SOURCES = [{ id: '1', kind: '내 문서', title: '임대차계약서.txt', quote: '제5조 보증금 반환', score: 0.7 }];
  h.click('viewSource', '1');
  assert.equal(h.location.href, 'http://local/chatbot.html');
  assert.equal(h.LC.S.reader.state, 'ready');
  assert.equal(h.LC.S.reader.isOwnDoc, true);
  assert.match(h.elements.app.innerHTML, /올리신 자료에서 답변이 참고한 대목입니다\./);
  assert.match(h.elements.app.innerHTML, /사건 자료 관리/);
});

test('narrow viewport starts with rail closed and opens on toggleRail', () => {
  const h = fullHarness({ innerWidth: 820 });
  assert.equal(h.LC.S.railOpen, false);
  assert.match(h.elements.app.innerHTML, /class="lc-rail is-closed"/);
  h.click('toggleRail');
  assert.equal(h.LC.S.railOpen, true);
  assert.match(h.elements.app.innerHTML, /class="lc-rail"/);
});

test('POST /chat/stream consumes ReadableStream without EventSource and stop aborts signal', async () => {
  const h = fullHarness();
  await settle();
  const requests = [];
  let aborted = false;
  let releaseRead;
  h.context.fetch = (url, opts) => {
    requests.push({ url, opts });
    if (url !== '/chat/stream') {
      return Promise.resolve({ ok: true, json: async () => ({ csrf_token: 'csrf-test-token' }) });
    }
    opts.signal.addEventListener('abort', () => { aborted = true; if (releaseRead) releaseRead({ done: true }); });
    let step = 0;
    return Promise.resolve({
      ok: true,
      body: {
        getReader() {
          return {
            read() {
              if (step === 0) {
                step += 1;
                const chunk = new TextEncoder().encode('data: ' + JSON.stringify({ type: 'thought', content: '검색 중' }) + '\n\n');
                return Promise.resolve({ done: false, value: chunk });
              }
              return new Promise(resolve => { releaseRead = resolve; });
            },
          };
        },
      },
    });
  };

  h.emit('input', { target: { id: 'userInput', value: '포스트 스트림 질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();

  assert.deepEqual(requests.map(r => r.url), ['/get_initial_state', '/chat/stream']);
  assert.equal(requests[1].opts.headers.get('X-CSRF-Token'), 'csrf-test-token');
  assert.equal(h.streams.length, 0);
  assert.equal(aborted, false);

  h.click('stop');
  assert.equal(aborted, true);
  assert.match(h.elements.app.innerHTML, /답변 생성을 중단했습니다\./);
});

test('LC.errorText translates security and limit errors into clear Korean notices', () => {
  const h = fullHarness();
  assert.match(h.LC.errorText(422, 'document_rejected'), /업로드를 거부/);
  assert.match(h.LC.errorText(413, 'payload_too_large'), /허용 한도를 초과/);
  assert.match(h.LC.errorText(429, 'daily_ai_quota_exceeded'), /AI 요청 한도/);
  assert.match(h.LC.errorText(429, 'rate_limit_exceeded'), /요청이 너무 많/);
  assert.match(h.LC.errorText(403, 'request_forbidden'), /보안 세션/);
  assert.equal(h.LC.errorText(400, '이미 한국어 안내입니다'), '이미 한국어 안내입니다');
});

test('POST /chat/stream 429 rate limit shows localized message in chat thread', async () => {
  const h = fullHarness();
  await settle();
  h.context.fetch = url => Promise.resolve(
    url === '/get_initial_state'
      ? { ok: true, json: async () => ({ csrf_token: 'csrf-test-token' }) }
      : { ok: false, status: 429, json: async () => ({ error: 'rate_limit_exceeded' }) }
  );
  h.emit('input', { target: { id: 'userInput', value: '질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();
  await settle();
  assert.match(h.elements.app.innerHTML, /요청이 너무 많거나 다른 작업이 진행 중입니다/);
});

test('LC.uploadFile surfaces 422 document_rejected in entry and dismissible toast alert', async () => {
  const h = fullHarness();
  await settle();
  h.context.fetch = url => Promise.resolve(
    url === '/get_initial_state'
      ? { ok: true, json: async () => ({ csrf_token: 'csrf-test-token' }) }
      : url === '/knowledge_base/status'
        ? { ok: true, json: async () => ({ chunk_count: 0 }) }
        : { ok: false, status: 422, json: async () => ({ error: 'document_rejected' }) }
  );
  h.LC.uploadFile({ name: 'fake.pdf' });
  await settle();
  await settle();
  await settle();

  assert.equal(h.LC.DOCS[0].state, '처리 실패');
  assert.match(h.LC.DOCS[0].error, /일치하지 않아 업로드를 거부/);
  assert.match(h.elements.app.innerHTML, /class="lc-toast" role="alert">.*fake\.pdf: .*업로드를 거부/);

  h.click('dismissNotice');
  assert.equal(h.LC.S.notice, '');
  assert.doesNotMatch(h.elements.app.innerHTML, /class="lc-toast"/);
});

test('cleanExcerpt strips case headers and role noise while preserving single-line quotes', () => {
  const h = fullHarness();
  const judgment = h.LC.cleanExcerpt(
    '대구지방법원서부지원-2017가단59465 · 판단 [역할: 기관·법원 판단]\n위 인정사실에 의하면 보증금을 반환할 의무가 있습니다.',
    '대구지방법원 서부지원 2017가단59465'
  );
  assert.equal(judgment.text, '위 인정사실에 의하면 보증금을 반환할 의무가 있습니다.');
  assert.equal(judgment.roleBadge.label, '법원 판단');
  assert.equal(judgment.roleBadge.tone, 'ok');

  const unknown = h.LC.cleanExcerpt(
    '서울중앙지방법원-2023가단5103393 [역할: 역할 미상 (판단·주장 구분 미확인)]\n원고는 임대차계약을 체결하였다.',
    '서울중앙지방법원 2023가단5103393'
  );
  assert.equal(unknown.text, '원고는 임대차계약을 체결하였다.');
  assert.equal(unknown.roleBadge, null);

  const statute = h.LC.cleanExcerpt('임대차는 그 등기가 없는 경우에도 대항력이 생긴다.', '주택임대차보호법 제3조');
  assert.equal(statute.text, '임대차는 그 등기가 없는 경우에도 대항력이 생긴다.');
  assert.equal(statute.roleBadge, null);
});

test('qualitative relevance tiers, list formatting, citation tightening, and collapsed dev/pilot chrome', async () => {
  const h = fullHarness();
  await settle();
  assert.equal(h.LC.relevanceTier(0.91).label, '높은 관련도');
  assert.equal(h.LC.relevanceTier(0.72).label, '관련 근거');
  assert.equal(h.LC.relevanceTier(0.35).label, '참고 근거');

  const initHtml = h.elements.app.innerHTML;
  assert.doesNotMatch(initHtml, /class="lc-pilot-wrap" open/);
  assert.doesNotMatch(initHtml, /id="refreshKnowledgeButton"/);

  h.click('toggleTools');
  assert.equal(h.LC.S.toolsOpen, true);
  assert.match(h.elements.app.innerHTML, /id="refreshKnowledgeButton"/);

  h.emit('input', { target: { id: 'userInput', value: '질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();

  const rawText = [
    '임대인은 보증금을 반환해야 합니다 ( [1] 참조).',
    '계약상 조치:\n1. **내용증명 발송**: <img src=x onerror=alert(1)> 기한을 명시합니다 ([1], [2] 참조).\n2. **임차권등기명령**: 관할 법원에 신청합니다.',
  ].join('\n\n');

  h.streams[0].push({
    type: 'final_response',
    chat_response: rawText,
    sources: [
      { source: '대구지방법원 2017가단59465', kind: '판례', quote: '대구지방법원-2017가단59465 [역할: 기관·법원 판단]\n보증금을 반환해야 합니다.', score: 0.94, chunk_id: 'c1' },
      { source: '임대차계약서.txt', kind: '내 문서', quote: '제5조 보증금 1억 원', score: 0.72 },
    ],
    questions: [],
  });
  h.streams[0].finish();
  await settle();

  const html = h.elements.app.innerHTML;
  assert.match(html, /class="lc-olist"><li><strong>내용증명 발송<\/strong>: &lt;img src=x onerror=alert\(1\)&gt;/);
  assert.doesNotMatch(html, /\(\s*<button[^>]*>\[1\]<\/button>\s*참조\s*\)/);
  assert.match(html, /임대인은 보증금을 반환해야 합니다 <button type="button" class="lc-cite"[^>]*>\[1\]<\/button>\./);
  assert.match(html, /기한을 명시합니다 <button[^>]*>\[1\]<\/button> <button[^>]*>\[2\]<\/button>\./);
  assert.match(html, /class="lc-role-pill is-ok">법원 판단<\/span>/);
  assert.match(html, /class="lc-rel is-high" title="검색 관련도 94%">.*높은 관련도/);
  assert.match(html, /class="lc-rel is-mid" title="검색 관련도 72%">.*관련 근거/);

  h.click('copy', '1');
  assert.equal(h.copied[0], rawText);
});

test('mobile sidebar drawer toggles open and closes on backdrop or Escape', () => {
  const h = fullHarness({ innerWidth: 420 });
  assert.doesNotMatch(h.elements.app.innerHTML, /lc-side is-open/);
  h.click('toggleSide');
  assert.equal(h.LC.S.sideOpen, true);
  assert.match(h.elements.app.innerHTML, /class="lc-side is-open"/);
  assert.match(h.elements.app.innerHTML, /class="lc-side-backdrop"/);
  h.click('closeSide');
  assert.equal(h.LC.S.sideOpen, false);
  h.click('toggleSide');
  h.emit('keydown', { key: 'Escape' });
  assert.equal(h.LC.S.sideOpen, false);
});

test('Cmd+K opens quick switcher on chat, hides duplicate bar on cases, and composer shows doc chips', async () => {
  const h = fullHarness();
  await settle();
  h.LC.DOCS = [{ name: '전세계약서.pdf', kind: '계약서', chunks: 2, state: '색인 완료' }];
  h.LC.render();
  assert.match(h.elements.app.innerHTML, /class="lc-doc-chips"[\s\S]*전세계약서\.pdf/);

  h.emit('keydown', { key: 'k', metaKey: true, preventDefault() {} });
  assert.equal(h.LC.S.quickOpen, true);
  assert.match(h.elements.app.innerHTML, /class="lc-modal lc-quick-modal"[\s\S]*전세계약서\.pdf/);
  h.emit('keydown', { key: 'Escape' });
  assert.equal(h.LC.S.quickOpen, false);

  const casesHarness = fullHarness({ pageFile: 'lc-cases.js' });
  assert.doesNotMatch(casesHarness.elements.app.innerHTML, /class="lc-ksearch"/);
});

test('openDocumentPreview fetches workspace-scoped full document text into reader modal', async () => {
  const h = fullHarness({ pageFile: 'lc-docs.js' });
  await settle();
  h.context.fetch = url => {
    if (String(url).startsWith('/knowledge_base/source')) {
      return Promise.resolve({ ok: true, json: async () => ({ ok: true, source: '임대차계약서.txt', chunk_count: 2, text: '제1조 목적\n\n제5조 보증금' }) });
    }
    return Promise.resolve({ ok: true, json: async () => ({ sources: [{ source: '임대차계약서.txt', chunk_count: 2 }], chunk_count: 2, conversations: [], csrf_token: 'csrf-tok' }) });
  };
  await h.LC.fetchKnowledgeBaseStatus();
  assert.match(h.elements.app.innerHTML, /data-act="previewDoc"/);
  await h.LC.openDocumentPreview('임대차계약서.txt');
  assert.equal(h.LC.S.reader.state, 'ready');
  assert.match(h.elements.app.innerHTML, /제1조 목적/);
  assert.match(h.elements.app.innerHTML, /OCR 오탈자가 없는지/);
});

test('active matter row embeds deleteCase button once conversation has messages', async () => {
  const h = fullHarness();
  await settle();
  assert.doesNotMatch(h.elements.app.innerHTML, /data-act="deleteCase"/);
  h.emit('input', { target: { id: 'userInput', value: '질문', style: {}, scrollHeight: 40 } });
  h.click('send');
  await settle();
  await settle();
  assert.match(h.elements.app.innerHTML, /class="lc-matter-del" data-act="deleteCase"/);
});

test('lc.css removes !important overrides and dragover toggles dropZone class without full render', () => {
  const css = fs.readFileSync(path.join(__dirname, '../static/lc.css'), 'utf8');
  assert.doesNotMatch(css, /!important/);
  assert.match(css, /\.lc-chip\.is-on/);
  assert.match(css, /\.lc-tabs/);

  const h = fullHarness({ pageFile: 'lc-docs.js' });
  const toggled = [];
  const dropZone = { classList: { toggle(cls, on) { toggled.push([cls, on]); } } };
  const origGet = h.context.document.getElementById;
  h.context.document.getElementById = id => (id === 'dropZone' ? dropZone : origGet(id));

  let renders = 0;
  const origRender = h.LC.render;
  h.LC.render = () => { renders += 1; return origRender(); };

  const inZoneEvt = { target: { closest: sel => (sel === '#dropZone' ? dropZone : null) }, preventDefault() {} };
  h.emit('dragover', inZoneEvt);
  h.emit('dragleave', inZoneEvt);
  assert.equal(renders, 0);
  assert.equal(toggled[0][0], 'is-drag');
  assert.equal(toggled[0][1], true);
  assert.equal(toggled[1][0], 'is-drag');
  assert.equal(toggled[1][1], false);
});

test('LC.render preserves active input focus and cursor selection across re-renders', async () => {
  const h = fullHarness();
  await settle();
  let focused = 0;
  let range = null;
  const userInput = {
    id: 'userInput',
    style: {},
    scrollHeight: 40,
    focus() { focused += 1; },
    setSelectionRange(s, e) { range = [s, e]; },
  };
  h.context.document.activeElement = { id: 'userInput', selectionStart: 3, selectionEnd: 5 };
  const origGet = h.context.document.getElementById;
  h.context.document.getElementById = id => (id === 'userInput' ? userInput : origGet(id));

  h.LC.render();
  assert.equal(focused, 1);
  assert.deepEqual(range, [3, 5]);
});
