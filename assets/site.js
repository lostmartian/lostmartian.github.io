// Light/dark switch: a sun in dark mode, a moon in light mode. The choice is remembered.
(function () {
  const b = document.getElementById('theme');
  if (!b) return;
  const sun = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></svg>';
  const moon = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5a8.5 8.5 0 1 0 10.7 10.7z"/></svg>';
  const dark = () => document.documentElement.getAttribute('data-theme') === 'dark';
  const sync = () => { b.innerHTML = dark() ? sun : moon; };
  b.addEventListener('click', () => {
    const t = dark() ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', t);
    try { localStorage.setItem('inference-theme', t); } catch (e) {}
    sync();
  });
  sync();
})();
