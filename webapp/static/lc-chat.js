/* 상담 페이지 */

(function () {
  const a = LC.ACCENT, esc = LC.esc;

  const P = {
    railTab: '전체',
    draft: '',
    pilot: false,    /* 명시적으로 켠 가상 계약에만 적용. 업로드 자료로 자동 활성화하지 않는다 */
    pilotIssue: 'rent-deduction',
    thinking: false,
    writing: '',     /* 답변 초안 — 검증 전. /chat draft 이벤트로 쌓이고 최종 답이 오면 사라진다 */
    extra: [],
    questions: [],   /* 최신 답변이 사용자에게 묻는 질문 — /chat final_response.questions */
    answering: '',   /* 사용자가 답하려고 고른 질문 */
    pinned: null,    /* 이 상담에 붙인 판례 — {chunk_id, title}. 매 답변의 근거 맨 앞에 들어간다 */
    conversation: 0, /* 열려 있는 상담 번호 — /get_initial_state.conversation */
    conversations: [],/* 질문이 있는 상담 목록, 최신순 — {id, title, started} */
    copied: -1
  };

  let sse = null;
  let abortCtrl = null;

  /* ---------- 화면 ---------- */

  function side(){
    LC.MATTERS = LC.consultations({ conversations: P.conversations, conversation: P.conversation }, title());
    LC.S.activeMatter = LC.MATTERS.findIndex(c => c.live);
    return `
<div style="display:flex;flex-direction:column;gap:18px;height:100%;min-height:0">
  <button class="lc-primary" data-act="newCase" style="display:flex;align-items:center;justify-content:center;gap:7px;padding:11px;border:0;border-radius:10px;background:${a};color:#fff;font-size:13.5px;font-weight:600;cursor:pointer;box-shadow:0 1px 2px rgba(22,24,29,.08)">${LC.icon('plus', 14, '#fff')} 새 상담</button>
  ${LC.matterList()}
  ${P.extra.length ? `<button class="lc-link" data-act="deleteCase" style="align-self:flex-start;margin:-10px 8px 0;padding:0;border:0;background:transparent;font-size:11.5px;color:#99a0a8;text-decoration:underline;cursor:pointer">이 상담 삭제</button>` : ''}
  <div style="margin-top:auto;display:flex;flex-direction:column;gap:4px;padding-top:12px;border-top:1px solid #efece5">
    <div style="padding:0 8px 4px;font-size:10px;font-weight:600;letter-spacing:.14em;color:#99a0a8">사건 자료</div>
    <a class="lc-ghost" href="documents.html" style="display:flex;align-items:center;justify-content:space-between;gap:9px;width:100%;padding:9px 10px;border-radius:10px;font-size:12.5px;color:#3b4048;text-decoration:none">
      <span style="display:flex;align-items:center;gap:8px">${LC.icon('doc', 14, '#6e757e')}계약서 · 자료 관리</span>
      <span style="font-family:ui-monospace,Menlo,monospace;font-size:10.5px;padding:1px 6px;border-radius:999px;background:#f0ede6;color:#6e757e">${LC.DOCS.length}</span>
    </a>
  </div>
</div>`;
  }

  const SUGGESTIONS = [
    { tag: '임대차', q: '전세 보증금을 못 돌려받고 있어요' },
    { tag: '노동·해고', q: '부당해고를 당한 것 같아요' },
    { tag: '소비자·환불', q: '온라인 구매 환불을 거절당했어요' }
  ];

  function title(){
    const first = P.extra.find(m => m.role === 'user');
    return first ? first.text.split('\n')[0] : '새 상담';
  }

  function emptyState(){
    return `
      <div class="lc-hero">
        <span class="lc-hero-crest">法</span>
        <div class="lc-hero-title">어떤 법률 문제가 있으신가요?</div>
        <div class="lc-hero-sub">상황을 편하게 적어주시면 관련 법령과 판례를 찾아 조문·사건번호 검증을 거친 근거와 함께 설명해 드립니다.</div>
        <div class="lc-starter-grid">
          ${SUGGESTIONS.map(s => `
          <button type="button" class="lc-starter-card" data-act="prompt" data-key="${esc(s.q)}">
            <span class="lc-tag">${esc(s.tag)}</span>
            <span style="font-size:13px;font-weight:500;line-height:1.55;color:#16181d">${esc(s.q)}</span>
            <span style="display:flex;align-items:center;gap:4px;font-size:11px;color:#6e757e">바로 입력 ${LC.icon('arrow', 12, '#6e757e')}</span>
          </button>`).join('')}
        </div>
      </div>`;
  }

  const SECTION_HEADERS = new Set(['취할 수 있는 조치', '추가로 확인이 필요한 사실', '불확실한 점', '확인된 사실', '미해결 사항·판단의 한계']);

  function linkCites(escaped, interactive){
    return escaped.replace(/\[(\d+)\]/g, (_, n) =>
      interactive && (LC.SOURCES || []).some(s => String(s.id) === n)
        ? `<button type="button" class="lc-cite" data-act="cite" data-key="${n}" title="근거 [${n}] 보기">[${n}]</button>`
        : `<span class="lc-cite-muted">[${n}]</span>`
    );
  }

  function formatAnswer(text, interactive){
    const blocks = String(text || '').trim().split(/\n{2,}/).filter(Boolean);
    if (!blocks.length) return '';
    return '<div class="lc-ans">' + blocks.map((block, i) => {
      if (block.startsWith('※')) {
        return `<div class="lc-notice${block.includes('확인 필요') ? ' lc-notice-warn' : ''}">${linkCites(esc(block), interactive)}</div>`;
      }
      const lines = block.split('\n');
      const head = lines[0].trim();
      if (SECTION_HEADERS.has(head) && lines.length > 1) {
        const rest = lines.slice(1);
        const items = rest.every(l => /^\s*-\s+/.test(l))
          ? `<ul class="lc-list">${rest.map(l => `<li>${linkCites(esc(l.replace(/^\s*-\s+/, '')), interactive)}</li>`).join('')}</ul>`
          : `<div class="lc-p">${linkCites(esc(rest.join('\n')), interactive)}</div>`;
        return `<div class="lc-sec"><div class="lc-sec-h">${esc(head)}</div>${items}</div>`;
      }
      if (i === 0 && blocks.length > 1 && !/^(?:판단 보류|정확히 안내하려면|오류:|답변 생성을 중단)/.test(block)) {
        return `<div class="lc-lead">${linkCites(esc(block), interactive)}</div>`;
      }
      return `<div class="lc-p">${linkCites(esc(block), interactive)}</div>`;
    }).join('') + '</div>';
  }

  function briefCard(m, i, lastAgentIdx){
    const label = m.text.startsWith('판단 보류') ? '판단 보류' : m.text.startsWith('정확히 안내하려면') ? '추가 사실 확인' : '법률 검토 답변';
    const verified = i === lastAgentIdx && (LC.SOURCES || []).length > 0;
    return `
    <div style="display:flex;justify-content:flex-start">
      <div class="lc-brief">
        <div class="lc-brief-head">
          <span style="display:flex;align-items:center;gap:7px;font-weight:600;color:#3b4048">
            <span style="width:18px;height:18px;border-radius:5px;background:${a};color:#fff;font-family:var(--font-serif);font-size:10px;display:inline-flex;align-items:center;justify-content:center">法</span>
            ${label}
            ${verified ? `<span class="lc-badge-ok">${LC.icon('check', 11, '#2e7d47')} 근거 ${LC.SOURCES.length}건 검증</span>` : ''}
          </span>
          <button type="button" class="lc-copy-btn" data-act="copy" data-key="${i}">${LC.icon('copy', 11)} ${P.copied === i ? '복사됨' : '복사'}</button>
        </div>
        <div class="lc-brief-body">${formatAnswer(m.text, i === lastAgentIdx)}</div>
      </div>
    </div>`;
  }

  function main(){
    let lastAgentIdx = -1;
    P.extra.forEach((m, i) => { if (m.role !== 'user') lastAgentIdx = i; });
    const stageText = LC.S.traceLines[LC.S.traceLines.length - 1] || (LC.TRACE_FALLBACK && LC.TRACE_FALLBACK[0]) || '처리 중';

    return `
${P.extra.length || P.thinking || LC.DOCS.length ? `
<div class="lc-chat-bar">
  <div style="display:flex;align-items:baseline;gap:10px;min-width:0">
    <div style="font-family:var(--font-serif);font-size:15.5px;font-weight:700;letter-spacing:-.01em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(title())}</div>
    <div style="flex:none;font-size:11.5px;color:#6e757e;white-space:nowrap">사건 자료 ${LC.DOCS.length}건</div>
  </div>
</div>` : ''}

<div style="flex:1;min-height:0;overflow:hidden;display:flex;flex-direction:column">
  <div id="thread" style="flex:1;min-height:0;overflow-y:auto;padding:24px 28px 14px">
    <div style="max-width:740px;margin:0 auto;display:flex;flex-direction:column;gap:18px">
      ${P.extra.length || P.thinking ? '' : emptyState()}

      ${P.extra.map((m, i) => m.role === 'user'
        ? `<div style="display:flex;justify-content:flex-end"><div class="lc-bubble-user">${esc(m.text)}</div></div>`
        : briefCard(m, i, lastAgentIdx)
      ).join('')}

      ${!P.thinking && P.questions.length ? `
      <div style="display:flex;flex-direction:column;gap:7px">
        <div style="font-size:11.5px;color:#6e757e">아래 질문에 답하시면 사건에 맞춰 더 좁혀서 안내합니다</div>
        ${P.questions.map(q => `<button class="lc-outline" data-act="answer" data-key="${esc(q)}" style="text-align:left;padding:10px 14px;border:1px solid ${P.answering === q ? a : '#e6e2da'};border-radius:11px;background:#fff;font-size:13px;line-height:1.6;color:#3b4048;cursor:pointer">${esc(q)}</button>`).join('')}
      </div>` : ''}

      ${P.thinking && P.writing ? `
      <div style="display:flex;justify-content:flex-start"><div class="lc-draft"><div style="margin-bottom:8px;font-size:11px;font-weight:600;letter-spacing:.08em;color:#99a0a8">작성 중 · 검증 전</div><span id="draftText">${esc(shownDraft())}</span></div></div>` : ''}

      ${P.thinking ? `
      <div class="lc-status-bar">
        <div style="display:flex;align-items:center;gap:10px;min-width:0">
          <span id="statusText" style="font-family:ui-monospace,Menlo,monospace;font-size:11.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(stageText)}</span>
          <span style="color:${a};animation:lpb 1s infinite">●</span>
        </div>
        <button type="button" class="lc-stop" data-act="stop">중단</button>
      </div>` : ''}

    </div>
  </div>

  <div class="lc-composer-dock">
    <div style="max-width:740px;margin:0 auto;display:flex;flex-direction:column;gap:7px">
      ${P.pinned ? `
      <div style="display:flex;align-items:center;gap:8px;padding:7px 12px;border-radius:10px;background:#eaf1f7;border:1px solid #c9d9e8;font-size:12px;color:#3b4048">
        <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">붙인 판례: <b style="font-weight:600">${esc(P.pinned.title)}</b> · 검색에서 고른 대목을 매 답변의 근거에 넣습니다</span>
        <button class="lc-link" data-act="detachCase" style="flex:none;border:0;background:transparent;font-size:11.5px;color:${a};cursor:pointer">떼기</button>
      </div>` : ''}
      ${P.answering ? `
      <div style="display:flex;align-items:center;gap:8px;padding:7px 12px;border-radius:10px;background:#f0ede6;font-size:12px;color:#3b4048">
        <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">답하는 질문: ${esc(P.answering)}</span>
        <button class="lc-ghost" data-act="cancelAnswer" title="취소" style="border:0;background:transparent;color:#6e757e;cursor:pointer">✕</button>
      </div>` : ''}
      <div class="lc-composer">
        <textarea id="userInput" rows="2" placeholder="${P.answering ? '답을 적어 주세요.' : '상황을 적어주시면 법령과 판례를 찾아 설명해 드립니다.'}">${esc(P.draft)}</textarea>
        <div class="lc-composer-bar">
          <div style="display:flex;align-items:center;gap:10px;min-width:0;flex-wrap:wrap">
            <button type="button" class="lc-outline" data-act="upload" title="자료 첨부" style="height:30px;display:inline-flex;align-items:center;gap:5px;padding:0 10px;border:1px solid #e6e2da;border-radius:8px;background:#faf9f6;font-size:11.5px;color:#3b4048;cursor:pointer">${LC.icon('plus', 13)} 자료 첨부${LC.DOCS.length ? ` (${LC.DOCS.length})` : ''}</button>
            <label style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;color:#6e757e;cursor:pointer"><input type="checkbox" id="pilotOptIn" ${P.pilot ? 'checked' : ''} ${P.thinking ? 'disabled' : ''}> 가상 계약 검토 파일럿</label>
            ${P.pilot ? `<label style="font-size:11.5px;color:#6e757e">쟁점 <select id="pilotIssue" ${P.thinking ? 'disabled' : ''} style="border:1px solid #e6e2da;border-radius:6px;padding:2px 6px;background:#fff;color:#3b4048">
              <option value="rent-deduction" ${P.pilotIssue === 'rent-deduction' ? 'selected' : ''}>보증금에서 월세 공제</option>
              <option value="clause-explanation" ${P.pilotIssue === 'clause-explanation' ? 'selected' : ''}>특약 설명</option>
            </select></label>` : ''}
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex:none">
            <span style="font-size:11px;color:#99a0a8">Enter 전송</span>
            ${P.thinking
              ? `<button type="button" class="lc-primary" id="sendButton" data-act="stop" title="생성 중단" style="width:36px;height:36px;display:flex;align-items:center;justify-content:center;border:0;border-radius:10px;background:#a63a35;color:#fff;cursor:pointer">${LC.icon('stop', 14, '#fff')}</button>`
              : `<button type="button" class="lc-primary" id="sendButton" data-act="send" title="전송 (Enter)" style="width:36px;height:36px;display:flex;align-items:center;justify-content:center;border:0;border-radius:10px;background:${a};color:#fff;cursor:pointer">${LC.icon('send', 16, '#fff')}</button>`}
          </div>
        </div>
      </div>
      ${P.pilot ? `<div style="padding:8px 11px;border-radius:9px;background:#faf9f6;border:1px solid #efece5;font-size:11.5px;line-height:1.55;color:#6e757e">고정된 가상 계약만 사용하며 업로드 자료·붙인 판례는 사용하지 않습니다. 실제 사건의 법적 결론을 검증하는 기능이 아닙니다. 쟁점당 확인 질문 1회, 요청당 추가 검색 1회로 제한됩니다. 서버 재시작 시 상담 식별자가 바뀌어 예산이 이어지지 않습니다.
      <details style="margin-top:4px"><summary style="cursor:pointer">사용할 가상 계약 보기</summary>가상 주택 임대차계약. 기간 2027-01-01부터 2028-12-31까지. 보증금 20,000,000원, 월 차임 700,000원. 특약: 임차인이 중도 퇴거하면 새 임차인이 들어올 때까지 차임을 부담하고, 임대인은 보증금에서 이를 공제할 수 있다. 별도의 중도 종료 합의는 계약서에 없음.</details></div>` : ''}
      <div style="font-size:11px;color:#99a0a8;text-align:center">법령·판례를 근거로 답변합니다 · 중요한 결정 전에는 근거 원문과 전문가 확인이 필요합니다</div>
    </div>
  </div>
</div>
<input type="file" id="fileUpload" accept=".pdf,.png,.jpg,.jpeg,.docx,.txt" style="display:none">`;
  }

  function rail(){
    return LC.evidenceRail({
      tab: P.railTab,
      footer: `
<div style="flex:none;border-top:1px solid #f0ede7;padding:14px 18px;display:flex;flex-direction:column;gap:8px">
  <div style="display:flex;align-items:center;gap:6px">
    <button class="lc-outline" data-act="refreshKb" id="refreshKnowledgeButton" style="flex:1;padding:6px;border:1px solid #e6e3dd;border-radius:8px;background:#fff;font-size:11px;color:#767d83;cursor:pointer">지식베이스 새로고침</button>
    <button class="lc-outline" data-act="clearKb" id="clearKnowledgeButton" style="flex:1;padding:6px;border:1px solid #e6e3dd;border-radius:8px;background:#fff;font-size:11px;color:#767d83;cursor:pointer">비우기</button>
  </div>
  ${LC.traceBlock()}
</div>`
    });
  }

  /* ---------- 서버 ---------- */

  function sendMessage(){
    const typed = (P.draft || '').trim();
    if (!typed || P.thinking) return;
    /* 고른 질문과 답을 한 메시지로 묶는다. 서버는 "두 달이요"가 어느 질문의 답인지 이 문장으로 안다. */
    const text = P.answering ? `상담의 질문: ${P.answering}\n답변: ${typed}` : typed;
    /* 한 제출에 한 번만 생성한다. SSE 재연결은 같은 POST의 요청 식별자를 재사용한다. */
    const payload = { message: text };
    if (P.pilot) Object.assign(payload, {pilot: true, issue_id: P.pilotIssue, request_id: crypto.randomUUID()});

    P.extra.push({ role:'user', text });
    P.draft = '';
    P.questions = [];
    P.answering = '';
    P.copied = -1;
    P.thinking = true;
    P.writing = '';
    /* 이전 답변의 근거 카드는 내린다. 초안이 나오는 동안 남아 있으면 새 답의 근거처럼 읽힌다 */
    LC.SOURCES = [];
    LC.S.activeSource = null;
    P.railTab = '전체';
    LC.S.traceLines = [];
    LC.pinThread = true;
    LC.render();

    function handleEvent(data, close){
      if (data.type === 'thought') { LC.S.traceLines.push(data.content); updateStage(data.content); }
      else if (data.type === 'draft') { growDraft(data.content); }
      else if (data.type === 'draft_reset') { if (P.writing) { P.writing = ''; renderKeepingInput(); } }
      else if (data.type === 'final_response') {
        P.extra.push({ role:'agent', text: data.chat_response });
        P.questions = data.questions || [];
        LC.SOURCES = sourceCards(data.sources);
        P.thinking = false; P.writing = ''; close(); LC.pinThread = true; LC.render();
      }
      else if (data.type === 'error') {
        P.extra.push({ role:'agent', text:'오류: ' + data.content }); P.thinking = false; P.writing = ''; close(); LC.pinThread = true; LC.render();
      }
      else if (data.type === 'stream_end') { P.thinking = false; P.writing = ''; close(); LC.render(); }
    }

    function openSse(){
      if (sse) sse.close();
      const qs = new URLSearchParams({ message: text });
      if (payload.pilot) qs.set('request_id', payload.request_id);
      let retried = false;
      function connect() {
        sse = new EventSource('/chat?' + qs.toString());
        const close = () => { if (sse) { sse.close(); sse = null; } };
        sse.onmessage = (event) => {
          try {
            handleEvent(JSON.parse(event.data), close);
          } catch (err) {
            console.error('SSE parse error:', err);
            P.extra.push({ role:'agent', text:'응답을 해석하는 중 오류가 발생했습니다.' });
            P.thinking = false; P.writing = ''; close(); LC.pinThread = true; LC.render();
          }
        };
        sse.onerror = () => {
          if (payload.pilot && !retried) { retried = true; close(); connect(); return; }
          P.extra.push({ role:'agent', text:'서버 연결이 끊어졌습니다.' });
          P.thinking = false; P.writing = ''; close(); LC.pinThread = true; LC.render();
        };
      }
      connect();
    }

    if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; }
    const postStream = !P.pilot && typeof AbortController !== 'undefined' && typeof TextDecoder !== 'undefined';
    if (postStream) abortCtrl = new AbortController();

    fetch(postStream ? '/chat/stream' : '/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify(payload),
      ...(postStream ? { signal: abortCtrl.signal } : {})
    }).then(async response => {
      if (!response.ok) throw new Error('Message rejected');
      if (!postStream || !response.body || typeof response.body.getReader !== 'function') {
        abortCtrl = null;
        openSse();
        return;
      }
      const reader = response.body.getReader(), dec = new TextDecoder();
      const close = () => { if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; } };
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop();
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          try { handleEvent(JSON.parse(line.slice(6)), close); }
          catch (err) { console.error('SSE parse error:', err); }
        }
      }
      if (P.thinking) { P.thinking = false; P.writing = ''; LC.pinThread = true; LC.render(); }
    }).catch((err) => {
      if (err && err.name === 'AbortError') return;
      console.error('Message send error:', err);
      P.extra.push({ role:'agent', text:'메시지를 보내는 중 오류가 발생했습니다.' });
      P.thinking = false; P.writing = ''; abortCtrl = null; LC.pinThread = true; LC.render();
    });
  }

  /* 초안의 인용 괄호 (S1), (S1, S2)는 지운다. 최종 번호 [1]은 답이 끝나야 정해진다.
     "S1은"처럼 문장 안에서 이름으로 쓴 ID는 지우면 조사만 남으므로 S1로 둔다 */
  const stripSourceIds = text => text
    .replace(/\s*[(]\s*(?:[SD]\d+\s*,?\s*)+[)]/g, '')
    .replace(/\[(?:LEGAL SOURCE |USER DOCUMENT )?([SD]\d+)\]/g, '$1');

  function updateStage(line){
    const el = document.getElementById('statusText');
    if (!el) { renderKeepingInput(); return; }
    el.textContent = line;
    const log = document.getElementById('thoughtsLog');
    if (log && typeof document.createElement === 'function') {
      const row = document.createElement('div');
      row.style.cssText = 'font-family:ui-monospace,Menlo,monospace;font-size:10.5px;line-height:1.65;color:#767d83';
      row.textContent = line;
      log.appendChild(row);
      log.scrollTop = log.scrollHeight;
    }
  }

  /* 초안은 글자마다 온다. 화면 전체를 다시 그리면 입력창이 새로 만들어져 쓰던 글의 포커스와
     한글 조합이 끊기므로, 처음 한 번만 그리고 그 뒤로는 초안 글자만 바꾼다 */
  function growDraft(piece){
    if (!P.thinking) return;
    const started = !P.writing;
    P.writing += piece;
    const node = document.getElementById('draftText');
    if (started || !node) { LC.pinThread = true; renderKeepingInput(); return; }
    const thread = document.getElementById('thread');
    const following = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 40;
    node.textContent = shownDraft();
    if (following) thread.scrollTop = thread.scrollHeight;
  }

  /* 분석은 보통 1,400자를 넘지 않는다(57개 중 최대 1,387자, 2026-10-17). 그보다 길면 모델이 같은 말을
     되풀이하는 중일 수 있으므로 초안을 더 늘리지 않는다. 상태 줄은 계속 단계를 보여 준다 */
  const DRAFT_SHOW = 1500;
  const shownDraft = () => {
    const text = stripSourceIds(P.writing);
    return text.length > DRAFT_SHOW ? text.slice(0, DRAFT_SHOW) + ' …' : text;
  };

  /* 초안이 나타나거나 지워질 때는 다시 그린다. 쓰고 있던 입력창의 포커스와 커서는 되돌린다.
     조합 중인 한글 한 글자는 그 자리에서 확정된다 */
  function renderKeepingInput(){
    const typing = document.activeElement && document.activeElement.id === 'userInput';
    const start = typing ? document.activeElement.selectionStart : 0, end = typing ? document.activeElement.selectionEnd : 0;
    LC.render();
    const input = typing && document.getElementById('userInput');
    if (input) { input.focus(); input.setSelectionRange(start, end); }
  }

  /* 서버의 근거 목록을 우측 패널의 카드로 */
  const sourceCards = sources => (sources || []).map((h, i) => ({ id: String(i + 1), kind: h.kind || '내 문서', title: h.source, quote: h.quote, score: h.score, chunkId: h.chunk_id }));

  /* 서버가 준 상담 상태를 화면 상태로 옮긴다. 근거는 그 상담의 마지막 답변 것이다 */
  function applyState(st){
    LC.SOURCES = sourceCards(st.sources);
    P.extra = (st.chat_history || []).map(m => ({ role: m.role === 'user' ? 'user' : 'agent', text: m.content }));
    P.conversation = st.conversation || 0;
    P.pinned = st.case || null;
    P.conversations = st.conversations || [];
  }

  async function fetchInitialState(){
    try {
      const r = await fetch('/get_initial_state');
      if (!r.ok) throw new Error(r.statusText);
      applyState(await r.json());
    } catch (err) {
      console.error('Initial state error:', err);
    }
    LC.pinThread = true;
    LC.render();
  }

  /* 판례 검색에서 고른 판례를 지금 상담에 붙이거나(chunkId) 뗀다(null). 입력 중인 글은 그대로 둔다 */
  async function attachCase(chunkId, title){
    try {
      const r = await fetch('/conversations/case', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ chunk_id: chunkId, title: title }) });
      if (!r.ok) throw new Error(r.statusText);
      applyState(await r.json());
    } catch (err) {
      console.error('Case attach error:', err);
    }
    LC.pinThread = true;
    LC.render();
  }

  /* 새 상담을 열거나 이전 상담을 다시 연다. 이전 상담의 기록은 서버에 남는다 */
  async function openConversation(path, body){
    if (sse) { sse.close(); sse = null; }
    if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; }
    try {
      const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
      if (!r.ok) throw new Error(r.statusText);
      applyState(await r.json());
      Object.assign(P, { draft: '', thinking: false, writing: '', railTab: '전체', questions: [], answering: '', copied: -1 });
      LC.S.activeSource = null;
      LC.S.traceLines = [];
    } catch (err) {
      console.error('Conversation open error:', err);
    }
    LC.pinThread = true;
    LC.render();
  }

  /* ---------- 등록 ---------- */

  LC.definePage({
    id: '상담',
    side, main, rail,
    afterRender: () => {
      const el = document.getElementById('userInput');
      if (el) { el.style.height = 'auto'; el.style.height = el.scrollHeight + 'px'; }
    },
    acts: {
      railTab: k => { P.railTab = k; },
      copy: k => {
        const idx = Number(k);
        const m = P.extra[idx];
        if (!m) return false;
        if (typeof navigator !== 'undefined' && navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(m.text).catch(() => {});
        }
        P.copied = idx;
        setTimeout(() => { if (P.copied === idx) { P.copied = -1; if (LC.render) LC.render(); } }, 1800);
      },
      cite: k => {
        const s = (LC.SOURCES || []).find(x => String(x.id) === String(k));
        if (!s) return false;
        if (LC.S.activeSource === s.id && LC.S.railOpen !== false) {
          if (LC.openSource) LC.openSource(s);
          return false;
        }
        LC.S.railOpen = true;
        LC.S.activeSource = s.id;
        LC.focusSource = s.id;
        P.railTab = '전체';
      },
      prompt: k => { P.draft = k; setTimeout(() => { const el = document.getElementById('userInput'); if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); } }, 0); },
      answer: k => { P.answering = k; setTimeout(() => { const el = document.getElementById('userInput'); if (el) el.focus(); }, 0); },
      cancelAnswer: () => { P.answering = ''; },
      detachCase: () => { attachCase(null); return false; },
      newCase: () => {
        openConversation('/conversations/new');
        if (location.search) history.replaceState(null, '', location.pathname);
        return false;
      },
      deleteCase: () => {
        if (confirm('이 상담의 대화를 지웁니다. 되돌릴 수 없습니다.')) openConversation('/conversations/delete');
        return false;
      },
      pickMatter: k => {
        const c = LC.MATTERS[Number(k)];
        if (c && !c.live) openConversation('/conversations/select', { id: c.id });
        return false;
      },
      send: () => { sendMessage(); return false; },
      stop: () => {
        if (!P.thinking) return false;
        if (sse) { sse.close(); sse = null; }
        if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; }
        P.thinking = false;
        P.writing = '';
        P.extra.push({ role: 'agent', text: '답변 생성을 중단했습니다.' });
        LC.pinThread = true;
      },
      upload: () => { const f = document.getElementById('fileUpload'); if (f) f.click(); return false; }
    },
    init: () => {
      const params = new URLSearchParams(location.search);
      const ask = params.get('ask'), chosen = params.get('case'), own = params.get('doc');
      if (ask) P.draft = ask + ' 판례가 제 사건에도 적용될 수 있나요?';
      if (own) P.draft = `올린 자료 "${own}"에 대해 묻습니다. `;   /* 내 자료는 서버가 질문에 맞는 대목을 찾아 함께 보낸다 */

      document.addEventListener('input', (e) => {
        if (e.target.id === 'userInput') {
          P.draft = e.target.value;
          e.target.style.height = 'auto';
          e.target.style.height = e.target.scrollHeight + 'px';
        }
      });

      document.addEventListener('keydown', (e) => {
        if (e.target.id === 'userInput' && e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendMessage();
        }
      });

      document.addEventListener('change', (e) => {
        if (e.target.id === 'pilotOptIn' && !P.thinking) { P.pilot = e.target.checked; LC.render(); }
        if (e.target.id === 'pilotIssue' && !P.thinking) { P.pilotIssue = e.target.value; }
        if (e.target.id === 'fileUpload' && e.target.files.length) LC.uploadFile(e.target.files[0]);
      });

      /* 판례 검색에서 넘어왔으면 그 판례를 이 상담에 붙인다. 주소에서 지워 두어 새로고침이 다시 붙이지 않게 한다 */
      if (chosen) { attachCase(chosen, ask || ''); history.replaceState(null, '', location.pathname); }
      else fetchInitialState();
    }
  });
})();
