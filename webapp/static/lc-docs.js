/* 사건 자료 페이지 */

(function () {
  const a = LC.ACCENT, esc = LC.esc;

  const P = { filter: '전체', drag: false };
  const KINDS = ['전체','계약서','문서','이미지 · OCR','판례'];

  function side(){
    return `
<div class="lc-col" style="gap:16px">
  <button class="lc-primary lc-btn-primary" data-act="upload" style="font-weight:500">${LC.icon('plus', 14, '#fff')} 자료 올리기</button>
  <input type="file" id="fileUpload" accept=".pdf,.png,.jpg,.jpeg,.docx,.txt" style="display:none">
  <div class="lc-col" style="gap:5px">
    <div class="lc-label" style="padding:0 8px 4px;letter-spacing:.16em">분류</div>
    ${KINDS.map(k => {
      const on = P.filter === k;
      const cnt = k === '전체' ? LC.DOCS.length : LC.DOCS.filter(d => d.kind === k).length;
      return `<button type="button" class="lc-chip${on ? ' is-on' : ''}" data-act="filter" data-key="${esc(k)}"><span>${esc(k)}</span><span class="lc-chip-count">${cnt}</span></button>`;
    }).join('')}
  </div>
  ${LC.matterList()}
</div>`;
  }

  function main(){
    const list = LC.DOCS.map((d, i) => ({ ...d, _i: i })).filter(d => P.filter === '전체' || d.kind === P.filter);
    return `
<div class="lc-scroll">
  <div class="lc-page-wrap">
    ${LC.pageHeader('사건 자료', '업로드한 계약서·판결문은 텍스트로 추출되어 답변 근거로 인용됩니다.')}
    <div class="lc-table-card">
      <div class="lc-doc-row lc-doc-head">
        <span>파일</span><span>분류</span><span>색인</span><span style="text-align:right">상태</span>
      </div>
      ${list.map(d => {
        const cls = d.state === '처리 중' ? 'lc-st-run' : d.state === '처리 실패' ? 'lc-st-err' : 'lc-st-ok';
        return `
      <div class="lc-doc-row">
        <div class="lc-col" style="gap:2px;min-width:0">
          ${d.state === '색인 완료'
            ? `<button type="button" class="lc-doc-name-btn lc-trunc" data-act="previewDoc" data-key="${d._i}" title="추출된 원문 미리보기">${esc(d.name)}</button>`
            : `<span class="lc-trunc" style="font-weight:500">${esc(d.name)}</span>`}
          ${d.state === '처리 실패' && d.error ? `<div class="lc-doc-err">${esc(d.error)}</div>` : ''}
        </div>
        <span class="lc-meta" style="font-size:12px">${esc(d.kind)}</span>
        <span class="lc-mono" style="color:var(--ink-3)">${d.chunks} 청크</span>
        <span class="lc-row" style="justify-content:flex-end">
          <span class="lc-st ${cls}"${d.error ? ` title="${esc(d.error)}"` : ''}>${d.state === '처리 중' ? '<span style="animation:lpb 1s infinite">●</span>' : ''}${esc(d.state)}</span>
          <button class="lc-link lc-btn-muted" data-act="remove" data-key="${d._i}" title="지식베이스에서 삭제" style="padding-left:2px;font-size:14px;line-height:1">×</button>
        </span>
      </div>`;
      }).join('')}
      ${list.length ? '' : `<div style="padding:26px 20px;font-size:13px;color:var(--ink-4);text-align:center">이 분류에 해당하는 자료가 없습니다</div>`}
      <div id="dropZone" class="lc-dropzone${P.drag ? ' is-drag' : ''}" data-act="upload">
        <span class="lc-row" style="width:40px;height:40px;justify-content:center;border-radius:11px;background:var(--surface-warm);color:var(--ink-2)">${LC.icon('upload', 18)}</span>
        <div style="font-size:13px;font-weight:500;color:var(--ink-2)">PDF · DOCX · 이미지를 끌어다 놓으세요</div>
        <div style="font-size:11.5px;color:var(--ink-4)">스캔 문서는 OCR로 텍스트를 추출합니다</div>
      </div>
    </div>
    <div class="lc-between" style="gap:12px;padding:14px 18px;border:1px solid var(--accent-border);border-radius:12px;background:var(--accent-soft)">
      <div style="font-size:12.5px;color:var(--ink-2)">색인된 자료는 상담 답변의 근거로 인용됩니다.</div>
      <span class="lc-row" style="gap:6px;font-size:11.5px;font-weight:500;color:var(--ink-2)">
        <span class="lc-dot" style="background:var(--ok)"></span>
        <span id="knowledgeSummary">${esc(LC.S.chunkLabel)}</span>
      </span>
    </div>
  </div>
</div>`;
  }

  LC.definePage({
    id: '사건 자료',
    side, main,
    acts: {
      filter: k => { P.filter = k; LC.S.sideOpen = false; },
      previewDoc: k => { const d = LC.DOCS[Number(k)]; if (d && LC.openDocumentPreview) LC.openDocumentPreview(d.name); return false; },
      remove: k => { LC.removeDoc(Number(k)); return false; },
      upload: () => { const f = document.getElementById('fileUpload'); if (f) f.click(); return false; },
      /* 상담을 고르면 그 상담을 열어 둔 채 상담 화면으로 간다 */
      pickMatter: k => {
        LC.S.sideOpen = false;
        const c = LC.MATTERS[Number(k)];
        const open = !c || c.live ? Promise.resolve() : LC.secureFetch('/conversations/select', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: c.id }) });
        open.catch(err => console.error('Conversation open error:', err)).then(() => { location.href = 'chatbot.html'; });
        return false;
      }
    },
    init: () => {
      fetch('/get_initial_state').then(r => r.json()).then(st => {
        LC.MATTERS = LC.consultations(st);
        LC.S.activeMatter = LC.MATTERS.findIndex(c => c.live);
        LC.render();
      }).catch(err => console.error('Initial state error:', err));
      document.addEventListener('change', (e) => {
        if (e.target.id === 'fileUpload' && e.target.files.length) LC.uploadFile(e.target.files[0]);
      });
      const inZone = e => e.target && e.target.closest && e.target.closest('#dropZone');
      const setDrag = (on) => {
        if (P.drag === on) return;
        P.drag = on;
        const z = document.getElementById('dropZone');
        if (z && z.classList && typeof z.classList.toggle === 'function') z.classList.toggle('is-drag', on);
      };
      document.addEventListener('dragover', e => { if (inZone(e)) { e.preventDefault(); setDrag(true); } });
      document.addEventListener('dragleave', e => { if (inZone(e)) setDrag(false); });
      document.addEventListener('drop', e => {
        if (!inZone(e)) return;
        e.preventDefault(); setDrag(false);
        const f = e.dataTransfer && e.dataTransfer.files[0];
        if (f) LC.uploadFile(f);
      });
    }
  });
})();
