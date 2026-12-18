'use strict';

// ------------------------------------------------------------------ basics
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const view = () => $('#view');

const FIELDS = [
  ['name', '姓名'], ['name_en', '英文姓名'], ['company', '公司'], ['company_en', '英文公司'],
  ['department', '部門'], ['title', '職稱'], ['title_en', '英文職稱'], ['address', '地址'],
  ['address_en', '英文地址'], ['website', '網站'], ['line_id', 'LINE'], ['tax_id', '統編'],
  ['tags', '標籤'], ['note', '備註'],
];
const LABEL = Object.fromEntries(FIELDS);
LABEL.phones = '電話'; LABEL.emails = 'Email';
const KINDS = { mobile: '手機', office: '電話', fax: '傳真', other: '其他' };
const ACTIONS = { create: '建立', merge: '新名片合併', edit: '編輯', delete: '刪除', restore: '還原', split: '拆出一張名片（合併時改掉的資料改回）' };
const state = { stats: {} };

async function api(method, url, body) {
  const opt = { method, headers: {} };
  if (body instanceof FormData) opt.body = body;
  else if (body !== undefined) { opt.headers['Content-Type'] = 'application/json'; opt.body = JSON.stringify(body); }
  const r = await fetch(url, opt);
  const isJson = (r.headers.get('content-type') || '').includes('json');
  const data = isJson ? await r.json() : await r.text();
  if (!r.ok) {
    const d = isJson ? data.detail : data;
    throw new Error(typeof d === 'string' ? d : (d ? JSON.stringify(d) : r.statusText));
  }
  return data;
}

let toastTimer;
function toast(msg, isError = false) {
  const t = $('#toast');
  t.textContent = msg;
  t.className = 'toast' + (isError ? ' error' : '');
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), isError ? 5000 : 2600);
}

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

function terms(q) {
  return (q || '').split(/\s+/).map((t) => t.replace(/^[^:：]+[:：]/, '').replace(/"/g, '')).filter((t) => t.length > 0);
}

// highlight on the raw text, escape each piece afterwards (never regex over escaped HTML)
function hl(text, q) {
  const s = String(text ?? '');
  const ts = terms(q).map((t) => t.toLowerCase()).filter(Boolean);
  if (!ts.length) return esc(s);
  const low = s.toLowerCase();
  const marks = new Array(s.length).fill(false);
  for (const t of ts) {
    for (let i = low.indexOf(t); i !== -1; i = low.indexOf(t, i + 1)) marks.fill(true, i, i + t.length);
  }
  let out = '';
  let i = 0;
  while (i < s.length) {
    let j = i;
    while (j < s.length && marks[j] === marks[i]) j++;
    out += marks[i] ? `<mark>${esc(s.slice(i, j))}</mark>` : esc(s.slice(i, j));
    i = j;
  }
  return out;
}

const telHref = (n) => 'tel:' + String(n).replace(/[^\d+]/g, '');
const phoneText = (p) => `${p.number}${p.ext ? ' #' + p.ext : ''}`;
const fmtTime = (s) => (s || '').replace('T', ' ').slice(0, 16);
const hashParams = () => new URLSearchParams((location.hash.split('?')[1]) || '');

// ------------------------------------------------------------------ boot / routing
// No accounts: the page is for the office network, everyone can upload and search.
async function boot() {
  await refreshStats();
  route();
}

async function refreshStats() {
  try {
    state.stats = await api('GET', '/api/stats');
    const b = $('#pending-badge');
    b.textContent = state.stats.pending;
    b.hidden = !state.stats.pending;
  } catch (e) { /* offline for a moment */ }
}
setInterval(() => { if (!document.hidden) refreshStats(); }, 15000);

const ROUTES = {
  search: () => viewSearch(),
  review: () => viewReview(),
  upload: () => viewUpload(),
  contact: (id) => viewContact(+id),
  admin: () => viewAdmin(),
};

function route() {
  const path = location.hash.replace(/^#\/?/, '').split('?')[0];
  const [name, arg] = path.split('/');
  const r = ROUTES[name] ? name : 'search';
  $$('[data-nav]').forEach((a) => a.classList.toggle('active', a.dataset.nav === r));
  stopUploadPolling();
  closeRecut();
  ROUTES[r](arg);
}
window.addEventListener('hashchange', route);

// ------------------------------------------------------------------ search
const SEARCH_ICON = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>';

function viewSearch() {
  const q = hashParams().get('q') || '';
  view().innerHTML = `
    <div class="searchbox">${SEARCH_ICON}
      <input id="q" type="search" value="${esc(q)}" placeholder="搜尋姓名、公司、職稱、電話、Email、地址…" autocomplete="off" autofocus>
    </div>
    <div class="search-meta">
      <span class="hint" id="meta"></span>
      <span class="row">
        <span class="hint">可指定欄位：<code>公司:宏達</code> <code>職稱:經理</code> <code>地址:台中</code></span>
        <a class="btn small" id="export" href="#">匯出 CSV</a>
      </span>
    </div>
    <div class="results" id="results"></div>
    <div class="row" style="justify-content:center;margin-top:14px"><button id="more" hidden>載入更多</button></div>`;
  const input = $('#q');
  let offset = 0;
  let seq = 0;
  const load = async (append = false) => {
    const qv = input.value.trim();
    const mine = ++seq;
    const res = await api('GET', `/api/contacts?q=${encodeURIComponent(qv)}&limit=50&offset=${offset}`);
    if (mine !== seq) return; // a newer keystroke's search is on its way; drop this stale answer
    const html = res.results.map((c) => resultItem(c, qv)).join('');
    $('#results').innerHTML = append ? $('#results').innerHTML + html : html;
    const st = state.stats;
    $('#meta').textContent = qv ? `找到 ${res.total} 位` : `共 ${st.contacts ?? res.total} 位聯絡人${st.companies ? `、${st.companies} 家公司` : ''} · 依最近更新排序`;
    $('#more').hidden = offset + res.results.length >= res.total;
    if (!res.total) {
      $('#results').innerHTML = qv
        ? `<div class="empty">找不到「${esc(qv)}」。試試較短的關鍵字，或只打電話後幾碼。</div>`
        : `<div class="empty">還沒有名片。到 <a href="#/upload">上傳</a> 掃描第一批名片吧。</div>`;
    }
    $('#export').href = `/api/contacts/export.csv?q=${encodeURIComponent(qv)}`;
  };
  const run = debounce(() => {
    offset = 0;
    history.replaceState(null, '', `#/search${input.value.trim() ? '?q=' + encodeURIComponent(input.value.trim()) : ''}`);
    load().catch((e) => toast(e.message, true));
  }, 220);
  input.addEventListener('input', run);
  $('#more').onclick = () => { offset += 50; load(true); };
  load().catch((e) => toast(e.message, true));
}

function resultItem(c, q) {
  const sub = [c.title || c.title_en, c.department, c.company || c.company_en].filter(Boolean);
  const phones = c.phones.slice(0, 2).map((p) => `<span>${KINDS[p.kind] || ''} ${hl(phoneText(p), q)}</span>`);
  const emails = c.emails.slice(0, 1).map((e) => `<span>${hl(e, q)}</span>`);
  const tags = (c.tags || '').split(/[,，\s]+/).filter(Boolean).map((t) => `<span class="chip">${esc(t)}</span>`).join('');
  const thumb = c.card_id
    ? `<img class="thumb" loading="lazy" src="/api/cards/${c.card_id}/image" alt="">`
    : '<div class="thumb none">無圖片</div>';
  return `
    <a class="result" href="#/contact/${c.id}">
      ${thumb}
      <div>
        <div class="r-name">${hl(c.name || c.name_en || c.company || '(未命名)', q)}${c.name && c.name_en ? `<span class="en">${hl(c.name_en, q)}</span>` : ''}${tags}</div>
        <div class="r-sub">${sub.map((s) => hl(s, q)).join(' · ')}</div>
        <div class="r-meta">${[...phones, ...emails].join('')}${c.address ? `<span>${hl(c.address, q)}</span>` : ''}</div>
      </div>
    </a>`;
}

// ------------------------------------------------------------------ contact form
function contactForm(v, { compact = false } = {}) {
  // compact (review screen) only hides the note box; every parsed field must stay in the form
  const f = (k, full = false, area = false) => `
    <div class="field${full ? ' full' : ''}"><label>${LABEL[k]}</label>
      ${area ? `<textarea data-f="${k}" rows="2">${esc(v[k])}</textarea>` : `<input data-f="${k}" value="${esc(v[k])}">`}
    </div>`;
  const phones = (v.phones || []).map(phoneRow).join('');
  const emails = (v.emails || []).map(emailRow).join('');
  return `
    <div class="form-grid">
      ${f('name')}${f('name_en')}${f('company')}${f('company_en')}${f('title')}${f('title_en')}${f('department')}${f('website')}
      <div class="field full"><label>電話</label><div class="multi" data-phones>${phones}</div>
        <button type="button" class="small ghost" data-add-phone>＋ 新增電話</button></div>
      <div class="field full"><label>Email</label><div class="multi" data-emails>${emails}</div>
        <button type="button" class="small ghost" data-add-email>＋ 新增 Email</button></div>
      ${f('address', true)}${f('address_en', true)}
      ${f('line_id')}${f('tax_id')}${f('tags', true)}
      ${compact ? extraBox(v.extra) : f('note', true, true)}
    </div>`;
}

// review only: text the parser could not place. Visible so nothing silently disappears;
// whatever is left in the box when confirming is saved to the contact's note.
function extraBox(extra) {
  return `<div class="field full"><label>其他辨識文字（沒歸到欄位的；確認後會存進備註，不需要可清空）</label>
    <textarea data-f="extra" rows="3">${esc(extra)}</textarea></div>`;
}

function phoneRow(p = { kind: 'mobile', number: '', ext: '' }) {
  return `<div class="phone-row">
    <select data-kind>${Object.entries(KINDS).map(([k, t]) => `<option value="${k}"${p.kind === k ? ' selected' : ''}>${t}</option>`).join('')}</select>
    <input data-number value="${esc(p.number)}" placeholder="號碼" inputmode="tel">
    <input data-ext value="${esc(p.ext)}" placeholder="分機">
    <button type="button" class="icon-btn ghost" data-del title="移除">✕</button></div>`;
}
function emailRow(e = '') {
  return `<div class="email-row"><input data-email value="${esc(e)}" placeholder="name@example.com" inputmode="email">
    <button type="button" class="icon-btn ghost" data-del title="移除">✕</button></div>`;
}

function wireForm(root, onChange = () => {}) {
  root.addEventListener('click', (e) => {
    const t = e.target.closest('button');
    if (!t) return;
    if (t.matches('[data-add-phone]')) $('[data-phones]', root).insertAdjacentHTML('beforeend', phoneRow());
    else if (t.matches('[data-add-email]')) $('[data-emails]', root).insertAdjacentHTML('beforeend', emailRow());
    else if (t.matches('[data-del]')) t.parentElement.remove();
    else return;
    onChange();
  });
  root.addEventListener('input', debounce(onChange, 250));
}

function readForm(root) {
  const out = {};
  $$('[data-f]', root).forEach((el) => (out[el.dataset.f] = el.value.trim()));
  out.phones = $$('.phone-row', root).map((r) => ({
    kind: $('[data-kind]', r).value, number: $('[data-number]', r).value.trim(), ext: $('[data-ext]', r).value.trim(),
  })).filter((p) => p.number);
  out.emails = $$('[data-email]', root).map((i) => i.value.trim()).filter(Boolean);
  return out;
}

// ------------------------------------------------------------------ contact detail
async function viewContact(id) {
  view().innerHTML = '<div class="empty"><span class="spinner"></span></div>';
  let data;
  try { data = await api('GET', `/api/contacts/${id}`); } catch (e) {
    view().innerHTML = `<div class="empty">${esc(e.message)}</div>`;
    return;
  }
  const { contact: c, cards, history: hist } = data;
  const firstFront = (cards.find((k) => !(k.front_id > 0)) || {}).id;
  const v = Date.now();  // a turned image has the same address: load it again
  // splitting a front takes its back along. Not for the card the contact was made from when it
  // is the only one; a card merged in later can always go (the contact goes back to before it)
  const canSplit = (k) => cards.some((o) => o.id !== k.id && (k.front_id > 0 || o.front_id !== k.id))
    || hist.some((h) => h.action === 'merge' && h.card_id === k.id);
  const imgs = cards.length
    ? cards.map((k) => `<figure><a href="/api/cards/${k.id}/image?v=${v}" target="_blank"><img src="/api/cards/${k.id}/image?v=${v}" alt="名片"></a>
        <figcaption>${k.front_id > 0 ? '背面' : k.id === firstFront ? '最新名片' : '舊名片'} · ${fmtTime(k.created_at)}</figcaption>
        <div class="card-tools">
          <button class="small" data-turn="0" data-card="${k.id}" title="逆時針轉 90°">↺ 旋轉</button>
          <button class="small" data-turn="1" data-card="${k.id}" title="順時針轉 90°">↻ 旋轉</button>
          ${canSplit(k) ? `<button class="small" data-split="${k.id}" title="這張不是這個人（或是另一個身分）：拆成另一位聯絡人">拆成另一位聯絡人</button>` : ''}
        </div></figure>`).join('')
    : '<div class="empty panel">沒有名片圖片（手動建立）</div>';

  const row = (label, html) => (html ? `<dt>${label}</dt><dd>${html}</dd>` : '');
  const phones = c.phones.map((p) => `${KINDS[p.kind] || ''} <a href="${telHref(p.number)}">${esc(phoneText(p))}</a>`).join('<br>');
  const emails = c.emails.map((e) => `<a href="mailto:${esc(e)}">${esc(e)}</a>`).join('<br>');
  const web = c.website ? `<a href="${esc(/^https?:/.test(c.website) ? c.website : 'http://' + c.website)}" target="_blank" rel="noopener">${esc(c.website)}</a>` : '';
  const mapLink = (a) => (a ? `${esc(a)} <a class="hint" target="_blank" rel="noopener" href="https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(a)}">地圖</a>` : '');

  view().innerHTML = `
    <div class="row" style="margin-bottom:12px"><a href="javascript:history.back()">← 返回</a>
      ${c.deleted ? '<span class="chip warn">已刪除</span>' : ''}</div>
    <div class="detail">
      <div class="cardimgs">${imgs}</div>
      <div class="panel" id="info">
        <h1>${esc(c.name || c.name_en || c.company || '(未命名)')} ${c.name && c.name_en ? `<span class="muted" style="font-size:16px;font-weight:500">${esc(c.name_en)}</span>` : ''}</h1>
        <div>${esc([c.title, c.department].filter(Boolean).join(' · '))}${c.title_en ? `<div class="muted">${esc(c.title_en)}</div>` : ''}</div>
        <dl class="kv">
          ${row('公司', esc(c.company) + (c.company_en ? `<div class="muted">${esc(c.company_en)}</div>` : ''))}
          ${row('電話', phones)}${row('Email', emails)}
          ${row('地址', mapLink(c.address))}${row('英文地址', esc(c.address_en))}
          ${row('網站', web)}${row('LINE', esc(c.line_id))}${row('統編', esc(c.tax_id))}
          ${row('標籤', esc(c.tags))}${row('備註', esc(c.note))}
        </dl>
        <div class="hint">建立 ${fmtTime(c.created_at)} · 更新 ${fmtTime(c.updated_at)}</div>
        <div class="actions">
          <button class="primary" id="edit">編輯</button>
          <a class="btn" href="/api/contacts/${c.id}/vcard">存到手機通訊錄 (vCard)</a>
          <button id="merge">合併重複…</button>
          ${c.deleted ? '<button id="restore">還原</button>' : '<button class="danger" id="del">刪除</button>'}
        </div>
        <div id="merge-box" hidden class="picker"></div>
        <div class="history"><h3>異動紀錄</h3><ul>${hist.map(historyItem).join('')}</ul></div>
      </div>
    </div>`;

  $('.cardimgs').addEventListener('click', async (e) => {
    const b = e.target.closest('button');
    if (!b || b.disabled) return;
    if (b.matches('[data-turn]')) {
      $$('.cardimgs button').forEach((x) => { x.disabled = true; });
      b.innerHTML = '<span class="spinner"></span>';
      try {
        await api('POST', `/api/cards/${b.dataset.card}/turn?clockwise=${b.dataset.turn === '1'}`);
      } catch (err) { toast(err.message, true); }
      viewContact(c.id);
    } else if (b.matches('[data-split]')) {
      const k = cards.find((x) => x.id === +b.dataset.split);
      const back = cards.some((x) => x.front_id === k.id);
      if (!confirm(`把這張名片${back ? '（連同背面）' : ''}拆成另一位聯絡人？\n\n當初合併這張時改掉的欄位（公司、職稱、電話…）會改回合併前的樣子，`
        + '新的聯絡人用這張名片確認時的資料建立。')) return;
      b.disabled = true;
      try {
        const r = await api('POST', `/api/cards/${k.id}/split`);
        const kept = r.kept.filter((f) => f !== 'merge_record');
        toast(r.kept.includes('merge_record')
          ? '已拆開。找不到這張名片的合併紀錄（例如後來整筆聯絡人合併過），原聯絡人的資料沒有改動，請自己檢查一下'
          : kept.length
            ? `已拆開。這些欄位合併後又改過，保持不變：${kept.map((f) => LABEL[f] || f).join('、')}`
            : '已拆成另一位聯絡人，合併時改掉的資料已改回');
        location.hash = `#/contact/${r.id}`;
      } catch (err) { toast(err.message, true); b.disabled = false; }
    }
  });

  $('#edit').onclick = () => editContact(c);
  if ($('#del')) $('#del').onclick = async () => {
    if (!confirm(`確定刪除「${c.name || c.name_en || c.company}」？（可在管理頁還原）`)) return;
    await api('DELETE', `/api/contacts/${c.id}`);
    toast('已刪除');
    location.hash = '#/search';
    refreshStats();
  };
  if ($('#restore')) $('#restore').onclick = async () => {
    await api('POST', `/api/contacts/${c.id}/restore`);
    toast('已還原');
    viewContact(c.id);
  };
  $('#merge').onclick = () => {
    const box = $('#merge-box');
    box.hidden = !box.hidden;
    if (box.hidden) return;
    contactPicker(box, `把「${c.name || c.name_en}」併入哪一位？（這筆的名片、電話、Email 會移過去，這筆會被刪除）`, async (target) => {
      if (target.id === c.id) return toast('不能合併到自己', true);
      if (!confirm(`把這筆併入「${target.name || target.name_en}」？`)) return;
      await api('POST', `/api/contacts/${c.id}/merge-into/${target.id}`);
      toast('已合併');
      location.hash = `#/contact/${target.id}`;
    }, c.name || c.name_en);
  };
}

function historyItem(h) {
  const ch = Object.entries(h.changes || {});
  const detail = ch.length
    ? '<div class="change">' + ch.map(([k, [o, n]]) => `${esc(LABEL[k] || k)}：${o ? `<s>${esc(o)}</s> → ` : ''}<b>${esc(n || '（清空）')}</b>`).join('<br>') + '</div>'
    : '';
  return `<li>${fmtTime(h.at)} · ${ACTIONS[h.action] || h.action}${detail}</li>`;
}

function editContact(c) {
  const box = $('#info');
  box.innerHTML = `<h2>編輯聯絡人</h2><div id="form">${contactForm(c)}</div>
    <div class="actions"><button class="primary" id="save">儲存</button><button id="cancel">取消</button></div>`;
  wireForm($('#form'));
  $('#cancel').onclick = () => viewContact(c.id);
  $('#save').onclick = async () => {
    try {
      const r = await api('PUT', `/api/contacts/${c.id}`, { fields: readForm($('#form')) });
      toast(Object.keys(r.changes).length ? '已儲存' : '沒有變更');
      viewContact(c.id);
    } catch (e) { toast(e.message, true); }
  };
}

function contactPicker(box, title, onPick, initial = '') {
  box.innerHTML = `<div class="hint">${esc(title)}</div>
    <input placeholder="搜尋聯絡人…" data-pick-q value="${esc(initial)}"><div class="picker-results"></div>`;
  const input = $('[data-pick-q]', box);
  const results = $('.picker-results', box);
  let items = [];
  const run = debounce(async () => {
    const r = await api('GET', `/api/contacts?q=${encodeURIComponent(input.value.trim())}&limit=8`);
    items = r.results;
    results.innerHTML = items.map((c, i) => `<button type="button" class="small" data-i="${i}">${esc(c.name || c.name_en || '(未命名)')}　<span class="muted">${esc([c.title, c.company || c.company_en].filter(Boolean).join(' · '))}</span></button>`).join('')
      || '<div class="hint">找不到</div>';
  }, 200);
  input.addEventListener('input', run);
  results.addEventListener('click', (e) => {
    const b = e.target.closest('[data-i]');
    if (b) onPick(items[+b.dataset.i]);
  });
  run();
  input.focus();
}

// ------------------------------------------------------------------ review
async function viewReview() {
  view().innerHTML = '<div class="empty"><span class="spinner"></span> 載入中…</div>';
  const data = await api('GET', '/api/review?limit=30');
  refreshStats();
  if (!data.count) {
    view().innerHTML = `<div class="empty"><h2>沒有待確認的名片</h2><p>新上傳的名片辨識完會出現在這裡。<a href="#/upload">去上傳</a></p></div>`;
    return;
  }
  const clear = data.cards.filter((c) => !c.matches.length || c.matches[0].strong).length;
  view().innerHTML = `
    <div class="review-head">
      <h1 style="margin:0">待確認 ${data.count} 張</h1>
      <span class="spacer"></span>
      <button class="primary" id="all">一鍵確認明確的</button>
    </div>
    <p class="hint">每張名片：檢查辨識結果、修正錯字，再選「建立新聯絡人」或「合併到既有聯絡人」（換工作、新版名片）。雙面掃描的名片（第 1 頁正面、第 2 頁背面）會自動配成一組：背面的英文資料併進欄位，確認時兩面圖片都存進同一位聯絡人；配錯了按「不是這張的背面」。「一鍵確認明確的」會：沒有相似的人 → 直接建立；手機 / 個人 Email / 姓名＋公司相同且姓名一致 → 自動合併；只有同名、姓名不同、只有公司共用信箱相同、沒有電話也沒有 Email（例如只有 logo）、或正反面看起來是兩個人的，留給你判斷（這頁約 ${clear} 張可自動處理）。</p>
    <div id="cards">${data.cards.map(reviewCard).join('')}</div>
    ${data.count > data.cards.length ? `<p class="hint">還有 ${data.count - data.cards.length} 張，處理完這批後重新整理。</p>` : ''}`;
  $('#all').onclick = async () => {
    $('#all').disabled = true;
    try {
      const r = await api('POST', '/api/review/confirm-all');
      toast(`新增 ${r.new} 位、合併 ${r.merged} 張${r.left ? `，${r.left} 張需要你判斷` : ''}`);
    } catch (e) { toast(e.message, true); }
    viewReview();
  };
  data.cards.forEach((card) => wireReviewCard($(`.rcard[data-id="${card.id}"]`), card));
}

const rotButtons = (id) => `
  <button class="small" data-rot="0" data-card="${id}" title="逆時針轉 90° 並重新辨識">↺ 旋轉</button>
  <button class="small" data-rot="1" data-card="${id}" title="順時針轉 90° 並重新辨識">↻ 旋轉</button>`;

function backSide(card) {
  const b = card.back;
  return `<div class="back-side">
    <div class="back-head"><b>背面</b> <span class="hint">${b.useful
      ? '背面的資料已併入右邊的欄位'
      : '背面沒有聯絡資料（logo、標語或空白），確認時圖片會一起存進這位聯絡人'}</span></div>
    ${b.look ? '<div class="note-warn">兩面的 Email／手機對不起來，可能是兩個人的名片疊在同一格，請確認是同一張名片</div>' : ''}
    <img src="/api/cards/${b.id}/image?v=${Date.now()}" alt="名片背面">
    <div class="row" style="margin-top:8px">
      ${rotButtons(b.id)}
      <button class="small" data-unpair="${b.id}" title="這兩張不是同一張名片的正反面：分開成兩張處理">不是這張的背面</button>
      <span class="spacer"></span>
      <span class="hint">${b.page > 1 ? `第${b.page}頁 ` : ''}#${b.idx}</span>
    </div>
  </div>`;
}

function reviewCard(card) {
  const raw = card.back ? `${card.ocr_text}\n\n── 背面 ──\n${card.back.ocr_text}` : card.ocr_text;
  return `<section class="rcard" data-id="${card.id}">
    <div>
      ${card.back ? '<div class="back-head"><b>正面</b></div>' : ''}
      <img src="/api/cards/${card.id}/image?v=${Date.now()}" alt="名片">
      <div class="row" style="margin-top:8px">
        ${rotButtons(card.id)}
        <button class="small" data-recut title="自動切錯了（例如好幾張連在一起）時，自己框出每張名片">✂ 重新切割</button>
        <span class="spacer"></span>
        <span class="hint">${esc(card.filename)}${card.page > 1 ? ` 第${card.page}頁` : ''} #${card.idx} · ${card.source === 'inbox' ? '掃描資料夾' : '網頁上傳'}</span>
      </div>
      ${card.back ? backSide(card) : ''}
      <details><summary>辨識原始文字（可複製）</summary><pre>${esc(raw)}</pre></details>
    </div>
    <div>
      <div class="choices" data-choices></div>
      <div data-diff></div>
      <div data-form>${contactForm(card.parsed, { compact: true })}</div>
      <div class="actions">
        <button class="primary" data-confirm>確認</button>
        <button class="danger" data-discard title="${card.back ? '正反面一起捨棄（不是名片、拍壞了、重複）' : '不是名片、拍壞了、或重複的背面'}">捨棄</button>
      </div>
    </div>
  </section>`;
}

// replace a review entry with fresh ones from the server (after rotating or splitting a pair)
function replaceReviewCard(el, cards) {
  const box = document.createElement('div');
  box.innerHTML = cards.map(reviewCard).join('');
  const els = [...box.children];
  el.replaceWith(...els);
  els.forEach((nel, i) => wireReviewCard(nel, cards[i]));
}

function wireReviewCard(el, card) {
  let matches = card.matches;
  let choice = matches.length && matches[0].strong ? `m:${matches[0].contact_id}` : 'new';
  let picked = null; // contact chosen via search

  const renderChoices = () => {
    const opts = matches.map((m) => {
      const c = m.contact;
      const label = `${esc(c.name || c.name_en || '(未命名)')}　<span class="muted">${esc([c.title, c.company || c.company_en].filter(Boolean).join(' · '))}</span>`;
      return `<label class="choice"><input type="radio" name="ch${card.id}" value="m:${m.contact_id}"${choice === `m:${m.contact_id}` ? ' checked' : ''}>
        <div>合併到 ${label} <span class="chip ${m.strong ? 'ok' : 'warn'}">${m.strong ? '很可能同一人' : '請確認'}</span>
        <div class="why">${m.reasons.map(esc).join('、')}</div></div></label>`;
    });
    if (picked && !matches.some((m) => m.contact_id === picked.id)) {
      opts.push(`<label class="choice"><input type="radio" name="ch${card.id}" value="m:${picked.id}" checked>
        <div>合併到 ${esc(picked.name || picked.name_en)} <span class="muted">${esc(picked.company || '')}</span><div class="why">手動選擇</div></div></label>`);
    }
    opts.push(`<label class="choice"><input type="radio" name="ch${card.id}" value="new"${choice === 'new' ? ' checked' : ''}><div>建立新聯絡人${matches.length ? '' : ' <span class="chip ok">資料庫裡沒有相似的人</span>'}</div></label>`);
    opts.push(`<label class="choice"><input type="radio" name="ch${card.id}" value="pick"${choice === 'pick' ? ' checked' : ''}><div>合併到其他聯絡人…</div></label>`);
    $('[data-choices]', el).innerHTML = opts.join('') + '<div data-picker class="picker" hidden></div>';
    renderDiff();
  };

  const target = () => {
    if (!choice.startsWith('m:')) return null;
    const id = +choice.slice(2);
    return (matches.find((m) => m.contact_id === id) || {}).contact || (picked && picked.id === id ? picked : null);
  };

  const renderDiff = () => {
    const t = target();
    const box = $('[data-diff]', el);
    const picker = $('[data-picker]', el);
    picker.hidden = choice !== 'pick';
    if (choice === 'pick' && !picker.innerHTML) {
      contactPicker(picker, '搜尋要合併的聯絡人：', (c) => { picked = c; choice = `m:${c.id}`; renderChoices(); }, card.parsed.name || card.parsed.name_en);
    }
    if (!t) { box.innerHTML = ''; return; }
    const v = readForm($('[data-form]', el));
    const rows = FIELDS.filter(([k]) => !['note', 'tags'].includes(k) && v[k] && v[k] !== (t[k] || ''))
      .map(([k, label]) => `<tr><td><input type="checkbox" data-apply="${k}" checked></td><td>${label}</td>
        <td class="old">${esc(t[k] || '（空）')}</td><td class="new">${esc(v[k])}</td></tr>`);
    const newPhones = v.phones.filter((p) => !t.phones.some((q) => q.number.replace(/\D/g, '') === p.number.replace(/\D/g, '')));
    const newEmails = v.emails.filter((e) => !t.emails.includes(e.toLowerCase()));
    box.innerHTML = rows.length || newPhones.length || newEmails.length
      ? `<table class="diff"><tr><th>更新</th><th>欄位</th><th>目前資料</th><th>這張名片</th></tr>${rows.join('')}</table>
         ${newPhones.length || newEmails.length ? `<p class="hint">會加入：${[...newPhones.map(phoneText), ...newEmails].map(esc).join('、')}（舊的電話與 Email 會保留）</p>` : ''}`
      : '<p class="hint">這張名片的資料和目前紀錄一致，合併只會加入圖片。</p>';
  };

  $('[data-choices]', el).addEventListener('change', (e) => {
    if (e.target.name === `ch${card.id}`) { choice = e.target.value; renderDiff(); }
  });
  // corrected a name / email / phone? look for matches again (the user's choice is kept)
  let lastKey = '';
  const rematch = debounce(async () => {
    const v = readForm($('[data-form]', el));
    const key = JSON.stringify([v.name, v.name_en, v.company, v.company_en, v.emails, v.phones.map((p) => p.number)]);
    if (key === lastKey) return;
    lastKey = key;
    try {
      const fresh = await api('POST', '/api/match', { fields: v });
      const t = target();
      if (t && !fresh.some((m) => m.contact_id === t.id)) picked = t; // keep the user's pick visible
      matches = fresh;
      if (choice !== 'pick') renderChoices(); // keep an open contact search as it is
    } catch (e) { /* keep the old suggestions */ }
  }, 700);
  wireForm($('[data-form]', el), () => { renderDiff(); rematch(); });
  renderChoices();
  lastKey = JSON.stringify((() => { const v = readForm($('[data-form]', el)); return [v.name, v.name_en, v.company, v.company_en, v.emails, v.phones.map((p) => p.number)]; })());
  const original = JSON.stringify(readForm($('[data-form]', el)));

  el.addEventListener('click', async (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.matches('[data-recut]')) return openRecut(card.upload_id, card.page);
    try {
      if (b.matches('[data-confirm]')) {
        if (choice === 'pick') return toast('請先搜尋並選擇要合併的聯絡人', true);
        const fields = readForm($('[data-form]', el));
        b.disabled = true;
        const body = choice === 'new'
          ? { mode: 'new', fields }
          : { mode: 'merge', contact_id: +choice.slice(2), fields, apply: $$('[data-apply]:checked', el).map((x) => x.dataset.apply) };
        const r = await api('POST', `/api/cards/${card.id}/confirm`, body);
        done(el, choice === 'new' ? '已建立新聯絡人' : '已合併', r.contact_id);
      } else if (b.matches('[data-discard]')) {
        await api('POST', `/api/cards/${card.id}/discard`);
        done(el, '已捨棄');
      } else if (b.matches('[data-rot]')) {
        if (JSON.stringify(readForm($('[data-form]', el))) !== original
            && !confirm('旋轉會重新辨識，你修改過的欄位會被新的辨識結果取代。繼續？')) return;
        b.disabled = true;
        b.innerHTML = '<span class="spinner"></span>';
        const r = await api('POST', `/api/cards/${b.dataset.card}/rotate?clockwise=${b.dataset.rot === '1'}`);
        replaceReviewCard(el, [r.card]);
      } else if (b.matches('[data-unpair]')) {
        if (JSON.stringify(readForm($('[data-form]', el))) !== original
            && !confirm('分開後兩張會各自重新顯示，你修改過的欄位會還原。繼續？')) return;
        b.disabled = true;
        const r = await api('POST', `/api/cards/${b.dataset.unpair}/unpair`);
        replaceReviewCard(el, r.cards);
        toast('已分開，兩張各自確認');
      }
    } catch (err) {
      b.disabled = false;
      if (b.matches('[data-rot]')) b.textContent = b.dataset.rot === '1' ? '↻ 旋轉' : '↺ 旋轉';
      toast(err.message, true);
    }
  });
}

function done(el, msg, cid) {
  el.innerHTML = `<div class="row" style="grid-column:1/-1">✓ ${esc(msg)}${cid ? ` <a href="#/contact/${cid}">查看</a>` : ''}</div>`;
  el.style.padding = '10px 16px';
  refreshStats();
  setTimeout(() => {
    el.remove();
    if (!$('.rcard') && location.hash.startsWith('#/review')) viewReview();
  }, 1400);
}

// ------------------------------------------------------------------ upload
let uploadTimer = null;
function stopUploadPolling() { clearInterval(uploadTimer); uploadTimer = null; }

function viewUpload() {
  const inbox = state.stats.inbox_dir || '';
  view().innerHTML = `
    <h1>上傳名片</h1>
    ${state.stats.ocr_problem ? `<div class="panel err" style="margin-bottom:12px">⚠ ${esc(state.stats.ocr_problem)}</div>` : ''}
    <div class="drop" id="drop">
      <div>手機：按「拍名片」，拍完自動上傳，可以連續拍。<br>電腦：把掃描的圖片或 PDF 拖到這裡。</div>
      <div class="big">
        <label class="btn primary">📷 拍名片<input type="file" id="cam" accept="image/*" capture="environment" hidden></label>
        <label class="btn">📁 選擇檔案（可多選）<input type="file" id="files" accept="image/*,.pdf,.heic,.heif,.tif,.tiff" multiple hidden></label>
      </div>
      <label class="inline hint"><input type="checkbox" id="split" checked> 一張圖裡可能有好幾張名片（自動切割）</label>
    </div>
    <div class="grid2" style="margin-top:16px">
      <div class="panel">
        <h3>印表機掃描最省事</h3> 
        <ol class="steps">
          <li>名片排在掃描玻璃上，<b>一次可放 4–8 張</b>，彼此留一點空隙。</li>
          <li>雙面名片：同一個檔案第 1 頁掃一面，每張原地翻面（或名片簿內頁整頁翻過來）第 2 頁掃另一面，系統會自動把正反面配成一組。</li>
          <li>掃描成 JPG 或 PDF（300 dpi 即可），用「掃描到資料夾」存到：<br><code>${esc(inbox)}</code></li>
          <li>系統每幾秒自動匯入，辨識完到「待確認」檢查。</li>
        </ol>
        <p class="hint">也可以設成 OneDrive / Google Drive 同步資料夾，手機掃描 App 存進去一樣會自動匯入。</p>
      </div>
      <div class="panel">
        <h3>拍照小技巧</h3>
        <ol class="steps">
          <li>名片放在深色桌面上，四個角都要入鏡。</li>
          <li>光線均勻、避免反光；稍微斜拍沒關係，系統會自動拉正。</li>
          <li>正反面都有資料就兩面都拍：先確認正面，背面會建議「合併」到同一人；只有 logo 的背面直接捨棄。</li>
        </ol>
      </div>
    </div>
    <h2 style="margin-top:22px">最近上傳 <span id="qstat" class="hint"></span></h2>
    <div class="panel" style="padding:6px 10px"><table class="table"><thead><tr><th>檔案</th><th>狀態</th><th>名片數</th><th>來源</th><th>時間</th></tr></thead><tbody id="ups"></tbody></table></div>`;

  const send = async (fileList) => {
    const files = [...fileList];
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f, f.name || 'photo.jpg'));
    fd.append('split', $('#split').checked ? 'true' : 'false');
    toast(`上傳中… ${files.length} 個檔案`);
    try {
      const res = await api('POST', '/api/uploads', fd);
      const bad = res.filter((r) => r.status === 'error' || r.status === 'duplicate');
      toast(bad.length ? bad.map((b) => `${b.filename}：${b.error}`).join('；') : `已上傳 ${res.length} 個檔案，辨識中…`, bad.length > 0);
      loadUploads();
      startPolling();
    } catch (e) { toast(e.message, true); }
  };
  $('#cam').onchange = (e) => { send(e.target.files); e.target.value = ''; };
  $('#files').onchange = (e) => { send(e.target.files); e.target.value = ''; };
  const drop = $('#drop');
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => send(e.dataTransfer.files));
  $('#ups').addEventListener('click', (e) => {
    const t = e.target.closest('[data-recut-upload]');
    if (t) openRecut(+t.dataset.recutUpload, 1);
  });
  loadUploads();
  startPolling();
}

const STATUS = { queued: '排隊中', processing: '辨識中…', done: '完成', error: '失敗', duplicate: '重複略過' };
async function loadUploads() {
  const tb = $('#ups');
  if (!tb) return 0;
  const r = await api('GET', '/api/uploads?limit=30');
  tb.innerHTML = r.uploads.map((u) => `<tr>
      <td>${esc(u.filename)}</td>
      <td class="status-${u.status}">${u.status === 'processing' ? '<span class="spinner"></span> ' : ''}${STATUS[u.status] || u.status}${u.error ? `<div class="hint">${esc(u.error)}</div>` : ''}</td>
      <td>${u.status === 'done' || (u.status === 'error' && u.card_count) ? `${u.card_count ? `<a href="#/review">${u.card_count} 張</a>` : '0 張'}
        <button class="small ghost" data-recut-upload="${u.id}" title="切錯了？自己框出每張名片">✂ 切割</button>` : ''}</td>
      <td>${u.source === 'inbox' ? '掃描資料夾' : '網頁上傳'}</td>
      <td class="hint">${fmtTime(u.created_at)}</td></tr>`).join('') || '<tr><td colspan="5" class="hint">還沒有上傳紀錄</td></tr>';
  $('#qstat').textContent = r.queued ? `（${r.queued} 個檔案辨識中）` : '';
  return r.queued;
}
function startPolling() {
  stopUploadPolling();
  let idle = 0;
  uploadTimer = setInterval(async () => {
    try {
      const q = await loadUploads();
      if (!q && ++idle > 5) stopUploadPolling();
      refreshStats();
    } catch (e) { stopUploadPolling(); }
  }, 2000);
}

// ------------------------------------------------------------------ admin
async function viewAdmin() {
  const deleted = await api('GET', '/api/contacts?deleted=true&limit=200');
  view().innerHTML = `
    <h1>管理</h1>
    <div class="grid2" id="admin">
      <div class="panel">
        <h3>已刪除的聯絡人（${deleted.total}）</h3>
        ${deleted.results.map((c) => `<div class="row" style="padding:4px 0;border-bottom:1px solid var(--line)">
          <a href="#/contact/${c.id}">${esc(c.name || c.name_en || '(未命名)')}</a><span class="muted">${esc(c.company)}</span>
          <span class="spacer"></span><button class="small" data-restore="${c.id}">還原</button></div>`).join('') || '<p class="hint">沒有</p>'}
      </div>
      <div class="panel">
        <h3>讓同事和手機連線</h3>
        <p class="hint">電腦：<code>${esc(state.stats.urls?.name)}</code><br>
          手機：<code>${esc(state.stats.urls?.phone)}</code></p>
        <img src="/api/qr.svg" alt="手機連線 QR code">
        <h3 style="margin-top:16px">掃描資料夾</h3>
        <p class="hint">印表機「掃描到資料夾」存到這裡，系統會自動匯入：<br><code>${esc(state.stats.inbox_dir || '')}</code></p>
        <h3 style="margin-top:16px">資料備份</h3>
        <p class="hint">所有資料都在伺服器電腦的 <code>data</code> 資料夾（資料庫 cards.sqlite3 與名片圖片）。定期把整個資料夾複製到隨身碟或雲端即可備份。</p>
        <h3 style="margin-top:16px">文字辨識</h3>
        <p class="hint">${esc(state.stats.ocr_engine || '')}${state.stats.ocr_problem ? `<br>⚠ ${esc(state.stats.ocr_problem)}` : ''}</p>
      </div>
    </div>`;
  $('#admin').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-restore]');
    if (!b) return;
    try {
      await api('POST', `/api/contacts/${b.dataset.restore}/restore`);
      toast('已還原');
      viewAdmin();
    } catch (err) { toast(err.message, true); }
  });
}

// ------------------------------------------------------------------ manual re-cut
// For pages the automatic cut gets wrong (cards packed edge to edge on a scan):
// draw a box around each card, then the page is cut and read again.
let recutEl = null;
let recutListeners = null; // AbortController for the window/document listeners of the open editor
function closeRecut() {
  if (recutListeners) { recutListeners.abort(); recutListeners = null; }
  if (!recutEl) return;
  recutEl.remove();
  recutEl = null;
  document.body.style.overflow = '';
}

async function openRecut(uploadId, page = 1) {
  closeRecut();
  let info;
  try { info = await api('GET', `/api/uploads/${uploadId}/pages/${page}`); } catch (e) { return toast(e.message, true); }
  closeRecut(); // another editor may have opened while we were waiting
  recutListeners = new AbortController();
  const { signal } = recutListeners;
  recutEl = document.createElement('div');
  recutEl.className = 'modal';
  recutEl.innerHTML = `
    <div class="modal-box">
      <div class="row modal-head">
        <h2 style="margin:0">重新切割${info.pages > 1 ? `（第 ${page} / ${info.pages} 頁）` : ''}</h2>
        ${info.pages > 1 ? `<button class="small" data-act="prev"${page <= 1 ? ' disabled' : ''}>上一頁</button><button class="small" data-act="next"${page >= info.pages ? ' disabled' : ''}>下一頁</button>` : ''}
        <span class="spacer"></span>
        <button class="small" data-act="del">刪除選取的框</button>
        <button class="small" data-act="clear">清掉未確認的框</button>
        <button class="small" data-act="close">取消</button>
        <button class="primary" data-act="apply">套用並重新辨識</button>
      </div>
      <p class="hint" style="margin:6px 0">在圖上<b>拖曳</b>框出每一張名片（手機用手指拖），點一下框可選取。綠框是已確認的名片，不會被改動。</p>
      <div class="stage"><img alt="" draggable="false"><svg></svg></div>
      <div class="hint" data-count></div>
    </div>`;
  document.body.appendChild(recutEl);
  document.body.style.overflow = 'hidden';
  const img = $('img', recutEl);
  const svg = $('svg', recutEl);
  let boxes = info.cards.filter((c) => c.quad && c.quad.length === 4)
    .map((c) => ({ kind: c.status === 'confirmed' ? 'locked' : 'keep', id: c.id, pts: c.quad, label: c.label }));
  let sel = -1;
  let drag = null;
  const scale = () => img.clientWidth / info.width;
  const toPage = (e) => {
    const r = img.getBoundingClientRect();
    const s = scale();
    return [Math.max(0, Math.min(info.width, (e.clientX - r.left) / s)), Math.max(0, Math.min(info.height, (e.clientY - r.top) / s))];
  };
  const rectPts = (a, b) => [[Math.min(a[0], b[0]), Math.min(a[1], b[1])], [Math.max(a[0], b[0]), Math.min(a[1], b[1])],
    [Math.max(a[0], b[0]), Math.max(a[1], b[1])], [Math.min(a[0], b[0]), Math.max(a[1], b[1])]];
  const modal = recutEl;
  const render = () => {
    if (!modal.isConnected) return;
    const s = scale();
    svg.setAttribute('width', img.clientWidth);
    svg.setAttribute('height', img.clientHeight);
    const poly = (pts, cls, i) => `<polygon points="${pts.map((p) => `${p[0] * s},${p[1] * s}`).join(' ')}" class="${cls}" ${i >= 0 ? `data-i="${i}"` : ''}/>`;
    svg.innerHTML = boxes.map((b, i) => poly(b.pts, `box ${b.kind}${i === sel ? ' sel' : ''}`, i)
      + `<text x="${b.pts[0][0] * s + 6}" y="${b.pts[0][1] * s + 20}" class="boxlabel">${i + 1}${b.kind === 'locked' ? ' ✓' : ''}</text>`).join('')
      + (drag && drag.cur ? poly(rectPts(drag.start, drag.cur), 'box drawing', -1) : '');
    const n = boxes.length;
    const locked = boxes.filter((b) => b.kind === 'locked').length;
    $('[data-count]', modal).textContent = `${n} 張名片${locked ? `（其中 ${locked} 張已確認）` : ''}`;
  };
  img.onload = render;
  img.src = `/api/uploads/${uploadId}/pages/${page}/image`;
  window.addEventListener('resize', render, { signal });

  // a press always starts a drag (so you can draw on top of a wrong whole-page box);
  // a click without moving selects the smallest box under the pointer
  const inside = (pt, pts) => {
    let c = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i];
      const [xj, yj] = pts[j];
      if ((yi > pt[1]) !== (yj > pt[1]) && pt[0] < ((xj - xi) * (pt[1] - yi)) / (yj - yi) + xi) c = !c;
    }
    return c;
  };
  const area = (pts) => Math.abs(pts.reduce((a, p, i) => { const q = pts[(i + 1) % pts.length]; return a + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
  svg.addEventListener('pointercancel', () => { drag = null; render(); });
  svg.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return; // left button / finger / pen only
    drag = { start: toPage(e), cur: null, x: e.clientX, y: e.clientY };
    svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener('pointermove', (e) => { if (drag) { drag.cur = toPage(e); render(); } });
  svg.addEventListener('pointerup', (e) => {
    if (!drag) return;
    const end = toPage(e);
    const moved = Math.hypot(e.clientX - drag.x, e.clientY - drag.y);
    const w = Math.abs(end[0] - drag.start[0]);
    const h = Math.abs(end[1] - drag.start[1]);
    const min = 0.03 * Math.min(info.width, info.height);
    if (moved < 6) {
      const hits = boxes.map((b, i) => [i, b]).filter(([, b]) => inside(end, b.pts)).sort((a, b) => area(a[1].pts) - area(b[1].pts));
      sel = hits.length ? hits[0][0] : -1;
    } else if (w > min && h > min) {
      boxes.push({ kind: 'new', pts: rectPts(drag.start, end) });
      sel = boxes.length - 1;
    }
    drag = null;
    render();
  });

  recutEl.addEventListener('click', async (e) => {
    const b = e.target.closest('[data-act]');
    if (!b) return;
    const act = b.dataset.act;
    if (act === 'close') return closeRecut();
    if (act === 'prev' || act === 'next') return openRecut(uploadId, page + (act === 'next' ? 1 : -1));
    if (act === 'del') {
      if (sel < 0) return toast('先點一下要刪除的框', true);
      if (boxes[sel].kind === 'locked') return toast('已確認的名片不能在這裡刪除', true);
      boxes.splice(sel, 1);
      sel = -1;
      return render();
    }
    if (act === 'clear') { boxes = boxes.filter((x) => x.kind === 'locked'); sel = -1; return render(); }
    if (act === 'apply') {
      const fresh = boxes.filter((x) => x.kind === 'new');
      b.disabled = true;
      b.innerHTML = `<span class="spinner"></span> 辨識 ${fresh.length} 張中…`;
      try {
        const r = await api('POST', `/api/uploads/${uploadId}/pages/${page}/recut`, {
          keep: boxes.filter((x) => x.kind === 'keep').map((x) => x.id),
          boxes: fresh.map((x) => x.pts),
        });
        closeRecut();
        toast(`已重新切割，新增 ${r.created.length} 張`);
        refreshStats();
        if (location.hash.startsWith('#/review')) viewReview(); else location.hash = '#/review';
      } catch (err) {
        b.disabled = false;
        b.textContent = '套用並重新辨識';
        toast(err.message, true);
      }
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') return closeRecut();
    if ((e.key === 'Delete' || e.key === 'Backspace') && sel >= 0 && boxes[sel].kind !== 'locked') {
      e.preventDefault();
      boxes.splice(sel, 1);
      sel = -1;
      render();
    }
  }, { signal });
}

boot().catch((e) => { view().innerHTML = `<div class="empty">無法連線到伺服器：${esc(e.message)}</div>`; });
