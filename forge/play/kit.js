// Runs one practice site and reads it the way Nyx reads a Chrome window.
const Q = new URLSearchParams(location.search), SEED = +Q.get('seed') || 1;
function rng(seed) {
  let a = (seed * 2654435761) >>> 0;
  const n = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const F = 'Ada Ben Carla Dario Elif Farid Greta Hugo Ines Jonas Kaya Liam Mei Nadia Omar Petra Quinn Rosa Sven Tara Uma Viktor Wanda Xavier Yara Zoe Anton Bianca Cyrus Delia Emil Fiona Goran Hana Ivan Julia Karim Lena Marco Noor Oscar Paula Rafael Selma Tomas Vera Will Ayumi Devin Esra Felix Gwen Isaac Joan'.split(' ');
  const L = 'Abel Bauer Castro Dahl Eriksen Ferrari Gomes Hartmann Ivanov Jensen Kowalski Lindqvist Moreau Novak Okafor Petrov Quist Rossi Sato Tanaka Ulrich Vargas Weber Xu Yilmaz Zimmer Adeyemi Brooks Chen Duarte Evans Fischer Grant Haddad Ito Jovanovic Khan Larsen Mendes Nair Osei Park Reyes Silva Thorne Vance Whitlock'.split(' ');
  const r = {next: n, int: (x, y) => Math.floor(x + n() * (y - x + 1)), pick: l => l[Math.floor(n() * l.length)], bool: (p = .5) => n() < p,
    shuffle: l => { l = [...l]; for (let i = l.length - 1; i > 0; i--) { const j = Math.floor(n() * (i + 1)); [l[i], l[j]] = [l[j], l[i]]; } return l; },
    sample: (l, k) => r.shuffle(l).slice(0, k), first: () => r.pick(F), last: () => r.pick(L),
    day: (x = 0, y = 364) => new Date(Date.UTC(2027, 0, 1 + r.int(x, y))).toISOString().slice(0, 10),
    nice: d => new Date(d + 'T00:00:00Z').toLocaleDateString('en-GB', {day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC'})};
  return r;
}
var S = null;
const $ = q => document.querySelector(q);
const esc = t => String(t ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const money = v => '$' + Number(v).toFixed(2);
function save() { localStorage.setItem('S', JSON.stringify(S)); }
function route() { const [p, q] = (location.hash.slice(1) || '').split('?'); return [p.split('/').filter(Boolean).map(x => { try { return decodeURIComponent(x); } catch { return x; } }), new URLSearchParams(q || '')]; }
// Some sites ask `page === 'orders'` for a place inside the site; page is the tab, the place is path[0]. Such places are given as page.
function place(p) { NX.places ??= new Set([...String(APP.draw).matchAll(/\bpage\s*===?\s*['"]([\w-]+)['"]/g)].map(m => m[1]).filter(x => !APP.tabs.some(t => t.page == x))); return NX.places.has(p[0]) ? p[0] : NX.page; }
function render() { const [p, q] = route(); const h = APP.draw(place(p), p, q); if (typeof h == 'string') $('#app').innerHTML = h; }
function go(x) { x = String(x ?? '').replace(/^#?\/?/, ''); if (location.hash.slice(1) == x) render(); else location.hash = x; }
function toast(t) { let e = $('#toast'); if (!e) { e = document.createElement('div'); e.id = 'toast'; e.setAttribute('role', 'status'); document.body.append(e); } e.textContent = t; e.style.display = 'block'; clearTimeout(e.t); e.t = setTimeout(() => e.style.display = 'none', 4000); }

const NX = {page: '', open: null, errors: [], now: [], slow: 0, turns: 0,
  copy: x => JSON.parse(JSON.stringify(x)),
  boot(page) {
    NX.page = page;
    addEventListener('error', e => NX.errors.push(String(e.message)));
    if (!localStorage.getItem('S')) { S = APP.world(rng(SEED)); localStorage.setItem('raw', JSON.stringify(S)); S = NX.copy(S); try { APP.tasks(S, rng(SEED * 17 + 3)); } catch (e) { S = JSON.parse(localStorage.getItem('raw')); } save(); localStorage.setItem('before', JSON.stringify(S)); }   // some tasks prepare the state
    S = JSON.parse(localStorage.getItem('S'));
    if (APP.css) { const c = document.createElement('style'); c.textContent = APP.css; document.head.append(c); }
    addEventListener('hashchange', () => { NX.turns++; if (NX.slow && Math.random() < .5) { $('#app').innerHTML = '<p role=status>Loading...</p>'; setTimeout(render, NX.slow); } else render(); scrollTo(0, 0); });
    NX.noise(Q.get('noise') || ''); render(); return NX.errors;
  },
  // Opens every page that can be reached by links: which ones throw, and which show the start page instead of their own
  crawl(most = 60) {
    const was = location.hash, seen = new Set(['']), list = [''], bad = [], text = () => $('#app').innerText.replace(/\s+/g, ' ').trim();
    history.replaceState(null, '', '#'); render(); const home = text();
    for (let k = 0; k < list.length && k < most; k++) {
      history.replaceState(null, '', '#' + list[k]);
      try { render(); } catch (e) { bad.push(`#${list[k]} throws ${String(e.message || e).slice(0, 120)}`); continue; }
      const t = text(), at = list[k].split(/[/?]/)[0];
      if (at && !['home', NX.page, 'dashboard', 'index', 'main'].includes(at) && t == home && !list[k].includes('?')) bad.push(`#${list[k]} shows the start page instead of its own page`);
      if (/undefined|NaN|\[object Object\]/.test(t)) bad.push(`#${list[k]} shows "${t.match(/.{0,30}(undefined|NaN|\[object Object\]).{0,20}/)[0]}"`);
      const kinds = {};
      for (const a of document.querySelectorAll('#app a[href^="#"]')) { const h = a.getAttribute('href').slice(1).replace(/^\//, ''), kind = h.replace(/[\w-]*\d[\w-]*/g, '1'); if (!seen.has(h) && (kinds[kind] = (kinds[kind] || 0) + 1) <= 2) { seen.add(h); list.push(h); } }
    }
    history.replaceState(null, '', was || '#'); render(); return [list.length, bad];
  },
  front() { S = JSON.parse(localStorage.getItem('S')); if (!document.activeElement?.matches('input,textarea,select')) render(); },
  // Things real pages have around their content
  noise(kind) {
    const r = rng(SEED * 31 + 7), add = (h, where = 'beforeend') => document.body.insertAdjacentHTML(where, h), out = 'this.closest("[data-n]").remove()';
    const junk = 'Careers|Press|About us|Investors|Blog|Partners|Affiliates|Gift cards|Accessibility|Terms of service|Privacy policy|Cookie settings|Sitemap|Status|Developers|Community|Contact us|Store locator|Newsroom|Sustainability|Download the app|Language: English|Report a problem|Security|Refer a friend'.split('|');
    if (kind.includes('f')) add(`<footer style="padding:20px;border-top:1px solid #ccc;margin-top:30px">${r.sample(junk, r.int(6, 22)).map(x => `<a href="javascript:void 0" style="margin-right:14px">${x}</a>`).join('')}<p>© 2027 ${esc(APP.name)}</p></footer>`);
    if (kind.includes('h')) add(`<div style="padding:4px 10px;background:#eee">${r.sample(junk, r.int(3, 9)).map(x => `<a href="javascript:void 0" style="margin-right:14px">${x}</a>`).join('')}</div>`, 'afterbegin');
    if (kind.includes('a')) add(`<aside aria-label="Sponsored" style="padding:12px;background:#fff6d8"><b>${r.pick(['Mattresses from $199', 'Learn a language in 3 weeks', 'Your PC may be slow', 'Cheap flights this weekend', 'New phone deals'])}</b> <a href="javascript:void 0">${r.pick(['Shop now', 'Learn more', 'Get offer', 'Start now'])}</a> <button onclick='${out.replace('[data-n]', 'aside')}'>${r.pick(['Close ad', 'Hide this ad'])}</button></aside>`, r.bool() ? 'afterbegin' : 'beforeend');
    const [yes, no] = r.pick([['Accept all', 'Reject all'], ['Agree', 'Only necessary'], ['Allow all cookies', 'Decline'], ['OK', 'Manage choices'], ['Got it', 'Cookie preferences']]);
    if (kind.includes('c')) add(`<div data-n style="position:fixed;left:0;right:0;bottom:0;z-index:90;padding:22px;background:#222;color:#fff"><p>We use cookies to make this site work and to improve it.</p><button onclick='${out}'>${yes}</button> <button onclick='${out}'>${no}</button></div>`);
    if (kind.includes('m')) add(`<dialog data-n id=nx_cookie><h3>Your privacy matters</h3><p>We and our partners store information on your device.</p><button onclick='${out}'>${yes}</button> <button onclick='${out}'>${no}</button></dialog>`), $('#nx_cookie').showModal();
    if (kind.includes('p')) { let k = 0; const at = r.int(2, 4); addEventListener('click', () => { if (++k == at) setTimeout(() => { if (document.querySelector('dialog[open]')) return; add(`<dialog data-n id=nx_pop><h3>${r.pick(['Get 10% off your next order', 'Enjoying ' + esc(APP.name) + '?', 'Subscribe to our newsletter', 'Turn on notifications?'])}</h3><button onclick='${out}'>${r.pick(['No thanks', 'Not now', 'Maybe later', 'Close'])}</button> <button onclick='${out}'>${r.pick(['Subscribe', 'Yes please', 'Sign me up', 'Allow'])}</button></dialog>`); $('#nx_pop').showModal(); }, 0); }, true); }
    if (kind.includes('s')) NX.slow = r.int(500, 1500);
  },

  // Reading ------------------------------------------------------------------------------------------------------
  shown(e) {
    if (!e.checkVisibility || !e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true}) || e.closest('[aria-hidden=true],[inert]')) return null;
    const m = document.querySelector('dialog[open]:modal') && [...document.querySelectorAll('dialog[open]')].filter(d => d.matches(':modal')).pop();
    if (m && !m.contains(e)) return null;
    const b = e.getBoundingClientRect(); return b.width > 1 && b.height > 1 ? b : null;
  },
  inview: b => b && b.left < innerWidth && b.left >= -2 && b.top >= -2 && b.top < innerHeight,
  text: e => (e.innerText ?? e.textContent ?? '').replace(/\s+/g, ' ').trim(),
  label(e) {
    const by = e.getAttribute('aria-labelledby'); if (by) { const t = by.split(/\s+/).map(i => document.getElementById(i)?.textContent || '').join(' ').trim(); if (t) return t; }
    const a = e.getAttribute('aria-label'); if (a) return a.trim();
    if (e.labels?.length) { const c = e.labels[0].cloneNode(true); c.querySelectorAll('select,textarea,input,button').forEach(x => x.remove()); const t = c.textContent.replace(/\s+/g, ' ').trim(); if (t) return t; }
    if (e.matches('input,textarea,select')) return (e.getAttribute('title') || e.getAttribute('placeholder') || '').trim();
    return NX.text(e) || (e.getAttribute('title') || '').trim() || e.querySelector('img[alt]')?.alt || '';
  },
  kind(e) {
    const t = e.tagName, r = e.getAttribute('role');
    if (t == 'SELECT') return 'Cmb';
    if (t == 'TEXTAREA') return 'Edit';
    if (t == 'INPUT') { const y = e.type; return y == 'checkbox' ? (r == 'switch' ? 'Btn' : 'Chk') : y == 'radio' ? 'Rad' : ['button', 'submit', 'reset'].includes(y) ? 'Btn' : y == 'hidden' ? null : 'Edit'; }
    if (r == 'tab') return 'Tab'; if (r == 'checkbox') return 'Chk'; if (r == 'radio') return 'Rad'; if (r == 'menuitem' || r == 'option') return 'Item';
    if (t == 'BUTTON' || r == 'button' || r == 'switch') return 'Btn';
    if ((t == 'A' && e.hasAttribute('href')) || r == 'link') return 'Link';
    if (t == 'SUMMARY') return 'Btn';
    return null;
  },
  read(all) {
    const controls = [], rows = [], links = [], els = [];
    const put = (b, s, k) => { s = s.replace(/\s+/g, ' ').trim(); if (s) rows.push([Math.round(b.top), Math.round(b.left), Math.round(b.bottom), Math.round(b.right), s, k]); };
    const walk = e => {
      if (!e) return;
      if (e.nodeType == 3) {
        if (!e.textContent.trim() || !NX.shown(e.parentElement)) return;
        const R = document.createRange(); R.selectNodeContents(e); const b = R.getBoundingClientRect();
        if (b.width > 0 && (all || NX.inview(b))) put(b, e.textContent, 50020);
        return;
      }
      if (e.nodeType != 1 || ['SCRIPT', 'STYLE', 'TEMPLATE', 'NOSCRIPT'].includes(e.tagName)) return;
      const k = NX.kind(e), b = NX.shown(e);
      if (!b) { if (getComputedStyle(e).display == 'contents' || (e.tagName == 'DIALOG' && e.open) || e.querySelector('dialog[open]')) e.childNodes.forEach(walk); else if (e.id == 'app') e.childNodes.forEach(walk); return; }
      const on = all || NX.inview(b);
      if (k) {
        let n = NX.label(e);
        if (e.type == 'submit' && e.tagName == 'INPUT') n = e.value || 'Submit';
        if (on) {
          if (n || k == 'Edit' || k == 'Cmb') { controls.push([k, n || (k == 'Edit' ? 'field' : 'dropdown'), e.disabled ? 0 : 1, Math.round(b.left), Math.round(b.top), Math.round(b.right), Math.round(b.bottom)]); els.push(e); }
          if (k == 'Link') { if (n) links.push([Math.round(b.top), Math.round(b.left), Math.round(b.bottom), Math.round(b.right), n.slice(0, 100), 50005]); }
          else if (k == 'Edit') put(b, e.type == 'password' ? `${n} = (password)` : `${n || 'field'} = "${(e.value || '').replace(/\s+/g, ' ').slice(0, 80)}"`, 50004);
          else if (k == 'Cmb') put(b, `${n || 'dropdown'} = "${e.selectedOptions[0]?.textContent.trim() || ''}" (dropdown: click it to see its choices)`, 50003);
          else if (k == 'Chk') put(b, `${n} ${(e.checked ?? e.getAttribute('aria-checked') == 'true') ? '[x]' : '[ ]'}`, 50002);
          else if (k == 'Rad') { if (e.checked ?? e.getAttribute('aria-checked') == 'true') put(b, `${n} (selected)`, 50013); }
          else if (e.getAttribute('aria-expanded') == 'false' || (e.tagName == 'SUMMARY' && !e.parentElement.open)) put(b, `${n} (collapsed: click to open)`, 50000);
          else if (e.getAttribute('aria-pressed') == 'true' || e.getAttribute('aria-checked') == 'true' || (e.getAttribute('role') == 'switch' && e.checked)) put(b, `${n} (on)`, 50000);
        }
        return;
      }
      if (on && (e.tagName == 'TD' || e.tagName == 'TH' || e.getAttribute('role') == 'cell')) { const c = NX.text(e); if (c && !e.querySelector('select,textarea')) put(b, c, 50029); }
      e.childNodes.forEach(walk);
    };
    walk(document.body);
    return {controls, rows, links, els};
  },
  short: s => s.length <= 32 ? s : s.slice(0, 19).trimEnd() + '…' + s.slice(-12).trimStart(),
  snap() {
    const g = NX.read(false), names = []; NX.now = [];
    g.controls.forEach(([k, n, on, ...box], i) => { if (on) { names.push([k + ':' + NX.short(n.replace(/\s+/g, ' ').trim()), box]); g.els[i].nx = names[names.length - 1][0].toLowerCase(); NX.now.push(g.els[i]); } });
    let menu = []; if (NX.open && !NX.open.isConnected) NX.open = null;
    if (NX.open) menu = [...NX.open.options].slice(0, 40).map(o => 'Item:' + NX.short(o.textContent.trim()));
    const f = document.activeElement, fk = f && f != document.body ? NX.kind(f) : null;
    return {menu, names, rows: g.rows, links: g.links, title: document.title, hash: location.hash, focus: fk == 'Edit' ? (NX.label(f) || 'field') : '', errors: NX.errors.splice(0), busy: !!NX.slow && /^Loading\.\.\.$/.test(NX.text($('#app')))};
  },

  // Acting -------------------------------------------------------------------------------------------------------
  async turn(h) { const n = NX.turns; if (location.hash.slice(1) == h.replace(/^#/, '')) return render(); location.hash = h; for (let i = 0; i < 100 && NX.turns == n; i++) await NX.wait(10); await NX.wait(5); },
  wait: ms => new Promise(f => setTimeout(f, ms)),
  match(label, n) {                                         // n: which one of the last list it was
    const e = n >= 0 ? NX.now[n] : null, low = label.toLowerCase().replace(/ \([^)]*\)$/, m => n >= 0 ? '' : m);
    if (e?.isConnected) return e;
    if (n >= 0) { const g = NX.read(false).els.filter(x => (NX.kind(x) + ':' + NX.short(NX.label(x).replace(/\s+/g, ' ').trim())).toLowerCase() == low), k = NX.now.slice(0, n).filter(x => x.nx == low).length; if (g[k]) return g[k]; }
    const g = NX.read(false), i = g.controls.findIndex(([k, n]) => (k + ':' + NX.short(n.replace(/\s+/g, ' ').trim())).toLowerCase() == low); if (i >= 0) return g.els[i];
    const a = NX.read(true), j = a.controls.findIndex(([k, n]) => (k + ':' + NX.short(n)).toLowerCase() == low); if (j >= 0) { a.els[j].scrollIntoView({block: 'center'}); return a.els[j]; }
    return null;
  },
  left() { const d = NX.dirty; NX.dirty = null; if (d?.isConnected) d.dispatchEvent(new Event('change', {bubbles: true})); },    // leaving a field tells the page
  async act(s) {
    const was0 = location.hash, turns0 = NX.turns; NX.at = null;
    if (s.op == 'click' || s.op == 'double' || s.op == 'right') {
      const l = String(s.target_label || '');
      if (l.startsWith('Item:') && NX.open) {
        const want = l.slice(5).toLowerCase().trim(), o = [...NX.open.options], n = x => NX.short(x.textContent.trim()).toLowerCase(), full = x => x.textContent.trim().toLowerCase();
        const p = o.find(x => n(x) == want || full(x) == want) || o.find(x => full(x).startsWith(want)) || o.find(x => full(x).includes(want));
        if (!p) return {ok: false, why: `no_target_point: '${l}' not in Visible controls; include x,y coordinates or use a keyboard shortcut`};
        const e = NX.open; NX.open = null; e.value = p.value; e.selectedIndex = o.indexOf(p); const name = NX.label(e);
        e.dispatchEvent(new Event('input', {bubbles: true})); e.dispatchEvent(new Event('change', {bubbles: true})); for (let i = 0; i < 100 && location.hash != was0 && NX.turns == turns0; i++) await NX.wait(10);
        await NX.wait(5); return {ok: true, picked: `${name || 'dropdown'} = "${p.textContent.trim()}"`};
      }
      let e = NX.match(l, s.n ?? -1); NX.open = null; if (NX.dirty && NX.dirty != e) { NX.left(); if (!e?.isConnected) e = NX.match(l, s.n ?? -1); }
      if (!e) return {ok: false, why: `no_target_point: '${l}' not in Visible controls; include x,y coordinates or use a keyboard shortcut`};
      if (e.disabled) return {ok: true, dead: true};
      const b = e.getBoundingClientRect(); NX.at = [(b.left + b.width / 2) / innerWidth, (b.top + b.height / 2) / innerHeight]; const top = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2), over = top?.closest('[data-n]');
      if (over && !over.contains(e)) return {ok: true, dead: true};
      if (document.activeElement != e) { document.activeElement?.blur?.(); e.focus?.(); }
      if (e.tagName == 'SELECT') { NX.open = e; return {ok: true}; }
      if (s.op == 'click' || s.op == 'double') { ['mousedown', 'mouseup'].forEach(t => e.dispatchEvent(new MouseEvent(t, {bubbles: true, cancelable: true}))); if (e.tagName == 'A' && e.target == '_blank') e.removeAttribute('target'); e.click(); if (s.op == 'double') e.dispatchEvent(new MouseEvent('dblclick', {bubbles: true})); }
    } else if (s.op == 'type') {
      const e = document.activeElement; if (!e || !['Edit'].includes(NX.kind(e))) return {ok: false, why: 'no text field has the cursor: click one first'};
      if (e.disabled || e.readOnly) return {ok: true, dead: true};
      const P = e.tagName == 'TEXTAREA' ? HTMLTextAreaElement : HTMLInputElement; let v = String(s.text ?? '');
      if (e.type == 'date' && !/^\d{4}-\d\d-\d\d$/.test(v)) { const d = new Date(v + ' UTC'); if (isNaN(d)) return {ok: false, why: 'that is not a date this field takes: write it like 2027-03-14'}; v = d.toISOString().slice(0, 10); }
      Object.getOwnPropertyDescriptor(P.prototype, 'value').set.call(e, v); NX.dirty = e;
      e.dispatchEvent(new InputEvent('input', {bubbles: true, data: v})); e.dispatchEvent(new KeyboardEvent('keyup', {bubbles: true, key: v.slice(-1)}));
    } else if (s.op == 'key') {
      const k = String(s.keys || '').toLowerCase(), e = document.activeElement || document.body;
      const name = {enter: 'Enter', tab: 'Tab', esc: 'Escape', escape: 'Escape', space: ' ', backspace: 'Backspace', delete: 'Delete', up: 'ArrowUp', down: 'ArrowDown', left: 'ArrowLeft', right: 'ArrowRight', pagedown: 'PageDown', pageup: 'PageUp', home: 'Home', end: 'End'}[k] || k;
      if (NX.open) { if (name == 'Escape' || name == 'Enter') NX.open = null; return {ok: true}; }
      const fine = e.dispatchEvent(new KeyboardEvent('keydown', {bubbles: true, cancelable: true, key: name, code: name}));
      if (name == 'Enter' && fine) {
        if (e.tagName == 'INPUT') { e.dispatchEvent(new Event('change', {bubbles: true})); NX.dirty = null; if (e.isConnected && e.form) { const b = [...e.form.elements].find(x => x.type == 'submit'); b ? b.click() : e.form.requestSubmit(); } }
        else if (e.matches('button,a')) e.click();
      } else if (name == 'Escape') { const d = [...document.querySelectorAll('dialog[open]')].pop(); d?.close(); }
      else if (name == 'Tab') { NX.left(); const g = NX.read(false).els.filter(x => !x.disabled), i = g.indexOf(e); (g[i + 1] || g[0])?.focus(); }
      else if (name == 'Backspace' && e.value !== undefined && NX.all && !e.readOnly) { e.value = ''; NX.dirty = e; e.dispatchEvent(new Event('input', {bubbles: true})); }
      else if (name == 'PageDown' || name == 'End') scrollBy(0, name == 'End' ? 1e6 : innerHeight * .9);
      else if (name == 'PageUp' || name == 'Home') scrollBy(0, name == 'Home' ? -1e6 : -innerHeight * .9);
      else if (name == ' ' && e.matches('button,input[type=checkbox]')) e.click();
      NX.all = k == 'ctrl+a'; if (e.isConnected) e.dispatchEvent(new KeyboardEvent('keyup', {bubbles: true, key: name}));
    } else if (s.op == 'scroll') {
      const d = (s.scroll_delta < 0 ? 1 : -1) * Math.round(innerHeight * .7), was = scrollY; scrollBy(0, d);
      if (scrollY == was) { const x = [...document.querySelectorAll('*')].filter(e => e.scrollHeight > e.clientHeight + 20 && /auto|scroll/.test(getComputedStyle(e).overflowY)).sort((a, b) => b.clientHeight - a.clientHeight)[0]; x?.scrollBy(0, d); }
      dispatchEvent(new Event('scroll'));
    } else return {ok: false, why: `${s.op} is not possible here`};
    await NX.wait(5);
    for (let i = 0; i < 100 && location.hash != was0 && NX.turns == turns0; i++) await NX.wait(10);     // the page change itself, however busy the PC is
    await NX.wait(5);
    return {ok: true};
  },
  find(words) {
    const g = NX.read(true), low = words.toLowerCase(), c = g.controls.map(([k, n], i) => [k + ':' + NX.short(n), n, g.els[i]]).filter(x => x[1].toLowerCase().includes(low));
    const t = g.rows.filter(x => x[4].toLowerCase().includes(low)); if (!c.length && !t.length) return null;
    const y = c.length ? c[0][2].getBoundingClientRect().top : t[0][0]; scrollBy(0, y - innerHeight * .3);
    return {matches: [...new Set([...c.map(x => x[0]), ...t.map(x => x[4])])].slice(0, 8), after: g.rows.filter(x => x[0] > y).slice(0, 10).map(x => x[4])};
  },

  // Tasks --------------------------------------------------------------------------------------------------------
  tasks() { const live = JSON.parse(localStorage.getItem('raw')); const keep = S; S = live; try { return [APP.tasks(live, rng(SEED * 17 + 3)), live]; } finally { S = keep; } },
  fill(live, now) { for (const k in live) delete live[k]; Object.assign(live, now); },
  judge(i, answer, state) {                                 // state: as text, else what is stored now
    const [t, live] = NX.tasks(), keep = S, now = JSON.parse(state || localStorage.getItem('S')); NX.fill(live, now); S = live;
    try { return !!t[i].check(live, String(answer || ''), JSON.parse(localStorage.getItem('before'))); } finally { S = keep; }
  },
  solve(i) { const [t, live] = NX.tasks(), keep = S; S = live; try { const a = t[i].solve(live); return [typeof a == 'string' ? a : 'Done.', JSON.stringify(live)]; } finally { S = keep; } },
  exam() {                                                  // are this site's tasks sound?
    const out = []; let t; try { t = NX.tasks()[0]; } catch (e) { return {broken: 'tasks() throws: ' + (e.stack || e).toString().slice(0, 300)}; }
    for (let i = 0; i < t.length; i++) {
      const o = {say: t[i].say}; try { o.idle = NX.judge(i, 'Done.'); const [a, s] = NX.solve(i); o.answer = a; o.good = NX.judge(i, a, s); o.changes = s != localStorage.getItem('before'); } catch (e) { o.error = String(e).slice(0, 200); }
      out.push(o);
    }
    return {tasks: out};
  }
};
