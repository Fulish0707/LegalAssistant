const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function sseResponse(events) {
  const chunk = new TextEncoder().encode(events.map(e => 'data: ' + JSON.stringify(e) + '\n\n').join(''));
  let sent = false;
  return {
    ok: true,
    body: {
      getReader() {
        return {
          read() {
            if (!sent) { sent = true; return Promise.resolve({ done: false, value: chunk }); }
            return Promise.resolve({ done: true });
          }
        };
      }
    }
  };
}

function harness(responder) {
  const listeners = {}, posts = [];
  let page, ids = 0;
  const LC = {
    ACCENT: '#123', esc: String, S: { traceLines: [] }, DOCS: [], SOURCES: [],
    render() {}, pill() { return ''; }, icon() { return ''; }, definePage(value) { page = value; },
  };
  LC.secureFetch = (url, options) => {
    posts.push({ url, body: JSON.parse(options.body), options });
    return responder(url, options, posts.length);
  };
  const context = {
    LC, console, URLSearchParams, AbortController, TextDecoder, setTimeout,
    crypto: { randomUUID() { return `request-000000000000-${++ids}`; } },
    location: { search: '', pathname: '/' },
    document: { getElementById() { return null; }, addEventListener(name, fn) { listeners[name] = fn; } },
    fetch: () => Promise.resolve({ ok: true, json: async () => ({ chat_history: [], conversations: [], sources: [], csrf_token: 'csrf-tok' }) }),
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../static/lc-chat.js'), 'utf8'), context);
  page.init();
  const type = text => listeners.input({ target: { id: 'userInput', value: text, style: {}, scrollHeight: 40 } });
  const change = (id, value) => listeners.change({ target: { id, value, checked: value } });
  return { page, posts, type, change, ids: () => ids };
}
const settle = () => new Promise(resolve => setImmediate(resolve));

test('default submit sends POST /chat/stream with request_id and never enables pilot', async () => {
  const h = harness(() => Promise.resolve(sseResponse([{ type: 'final_response', chat_response: '답변', sources: [], questions: [] }])));
  assert.match(h.page.main(), /가상 계약 검토 파일럿/);
  assert.doesNotMatch(h.page.main(), /id="pilotOptIn"[^>]*checked/);
  h.type('기본 질문'); h.page.acts.send(); await settle();
  assert.equal(h.posts[0].url, '/chat/stream');
  assert.equal(h.posts[0].body.message, '기본 질문');
  assert.equal(h.posts[0].body.request_id, 'request-000000000000-1');
  assert.equal('pilot' in h.posts[0].body, false);
  assert.equal(h.ids(), 1);
});

test('opt-in issue and identity survive POST /chat retry, new message gets new id', async () => {
  let attempt = 0;
  const h = harness(() => {
    attempt += 1;
    if (attempt === 1) return Promise.reject(new Error('network drop'));
    return Promise.resolve(sseResponse([{ type: 'final_response', chat_response: '판단 보류', sources: [], questions: [] }]));
  });
  h.change('pilotOptIn', true); h.change('pilotIssue', 'clause-explanation');
  h.type('특약 설명'); h.page.acts.send(); await settle(); await settle();
  assert.equal(h.posts.length, 2);
  assert.equal(h.posts[0].url, '/chat');
  assert.equal(h.posts[0].body.pilot, true);
  assert.equal(h.posts[0].body.issue_id, 'clause-explanation');
  assert.equal(h.posts[0].body.request_id, 'request-000000000000-1');
  assert.equal(h.posts[1].url, '/chat');
  assert.equal(h.posts[1].body.request_id, 'request-000000000000-1');
  assert.equal(h.ids(), 1);
  h.type('다음 메시지'); h.page.acts.send(); await settle();
  assert.equal(h.posts[2].body.request_id, 'request-000000000000-2');
});

test('pilot transport retry is bounded to one reconnect', async () => {
  const h = harness(() => Promise.reject(new Error('network drop')));
  h.change('pilotOptIn', true); h.type('파일럿 질문'); h.page.acts.send(); await settle(); await settle();
  assert.equal(h.posts.length, 2);
  assert.equal(h.posts[0].body.request_id, h.posts[1].body.request_id);
  assert.equal(h.ids(), 1);
});
