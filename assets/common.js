// Shared helpers: progress bar, saved checklists, theme toggle, PDF export.
(function () {
  // ---------- reading progress bar ----------
  const bar = document.createElement('div');
  bar.className = 'progress';
  document.body.prepend(bar);
  const update = () => {
    const h = document.documentElement;
    const max = h.scrollHeight - h.clientHeight;
    bar.style.width = (max > 0 ? (h.scrollTop / max) * 100 : 0) + '%';
  };
  document.addEventListener('scroll', update, { passive: true });
  update();

  // ---------- checklists remember their state ----------
  document.querySelectorAll('input[type=checkbox][data-key]').forEach((cb) => {
    const key = 'inference-school:' + cb.dataset.key;
    cb.checked = localStorage.getItem(key) === '1';
    cb.addEventListener('change', () => {
      localStorage.setItem(key, cb.checked ? '1' : '0');
      document.dispatchEvent(new CustomEvent('checklist-change'));
    });
  });

  // ---------- nav tools: theme toggle + Save as PDF ----------
  const nav = document.querySelector('.topnav');
  if (nav) {
    const tools = document.createElement('span');
    tools.className = 'nav-tools';

    if (!document.body.classList.contains('home')) {
      const pdf = document.createElement('button');
      pdf.className = 'tool-btn';
      pdf.type = 'button';
      pdf.textContent = 'Save as PDF';
      pdf.title = 'Opens the print dialog. Choose "Save as PDF" as the destination.';
      pdf.addEventListener('click', () => window.print());
      tools.appendChild(pdf);
    }

    const theme = document.createElement('button');
    theme.className = 'tool-btn';
    theme.type = 'button';
    const label = () => {
      theme.textContent = document.documentElement.getAttribute('data-theme') === 'dark' ? 'Light mode' : 'Dark mode';
    };
    theme.addEventListener('click', () => {
      const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('inference-theme', next); } catch (e) { /* private mode */ }
      label();
    });
    label();
    tools.appendChild(theme);
    nav.appendChild(tools);
  }

  // ---------- printing: open every quiz answer, then restore ----------
  let closed = [];
  window.addEventListener('beforeprint', () => {
    closed = [...document.querySelectorAll('details:not([open])')];
    closed.forEach((d) => d.setAttribute('open', ''));
  });
  window.addEventListener('afterprint', () => {
    closed.forEach((d) => d.removeAttribute('open'));
    closed = [];
  });
})();
