// Shared by the mock sites: state lives on the test server, so a reload or a second tab sees the same thing.
const APP = location.pathname.split('/').pop().replace('.html', '');
let S = null;
const esc = t => String(t).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const $ = q => document.querySelector(q);
const money = v => '$' + v.toFixed(2);
async function boot(draw) {
  S = await (await fetch('/state/' + APP)).json();
  window.addEventListener('hashchange', () => { draw(); scrollTo(0, 0); });
  draw();
}
function save() { return fetch('/state/' + APP, {method: 'POST', body: JSON.stringify(S)}); }
function hash() { const [p, q] = (location.hash.slice(1) || '').split('?'); return [p.split('/').filter(Boolean), new URLSearchParams(q || '')]; }
function toast(t) { let e = $('#toast'); if (!e) { e = document.createElement('div'); e.id = 'toast'; e.setAttribute('role', 'status'); document.body.append(e); } e.textContent = t; e.style.display = 'block'; clearTimeout(e.t); e.t = setTimeout(() => e.style.display = 'none', 4000); }
