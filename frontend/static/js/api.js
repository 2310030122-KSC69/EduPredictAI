// api.js - Shared utilities, CSRF protection, SVG icons, modals, toasts, and charts

function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  const bd = document.getElementById('sidebarBackdrop');
  if (!sb) return;
  const isOpen = sb.classList.toggle('open');
  if (bd) bd.classList.toggle('active', isOpen);
}

// Close sidebar on outside click (mobile)
document.addEventListener('click', function (e) {
  const sb = document.getElementById('sidebar');
  const btn = document.querySelector('.menu-btn');
  const bd = document.getElementById('sidebarBackdrop');
  if (sb && sb.classList.contains('open') && !sb.contains(e.target) && (!btn || !btn.contains(e.target))) {
    sb.classList.remove('open');
    if (bd) bd.classList.remove('active');
  }
});

function cleanInput(val) {
  return typeof val === 'string' ? val.trim().replace(/\s+/g, ' ') : val;
}

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatCurrency(val) {
  const n = Number(val || 0);
  return '₹' + n.toLocaleString('en-IN');
}

function formatCompactCurrency(val) {
  const n = Number(val || 0);
  if (n >= 100000) return '₹' + (n / 100000).toFixed(1) + 'L';
  if (n >= 1000) return '₹' + (n / 1000).toFixed(1).replace(/\.0$/, '') + 'K';
  return '₹' + n.toLocaleString('en-IN');
}

function gradeBadgeClass(grade) {
  return {
    'O': 'badge-green',
    'A+': 'badge-green',
    'A': 'badge-blue',
    'B+': 'badge-blue',
    'B': 'badge-yellow',
    'C': 'badge-orange',
    'F': 'badge-red'
  }[grade] || 'badge-orange';
}

// Automatically attach CSRF token to state-changing requests
(function () {
  const originalFetch = window.fetch;

  window.fetch = function (input, init = {}) {
    const request = input instanceof Request ? input : null;
    const method = (init.method || request?.method || 'GET').toUpperCase();

    if (['POST', 'PUT', 'PATCH', 'DELETE'].includes(method)) {
      const url = new URL(
        request ? request.url : input,
        window.location.href
      );

      if (url.origin === window.location.origin) {
        const token = document.querySelector(
          'meta[name="csrf-token"]'
        )?.content;

        const headers = new Headers(
          init.headers || request?.headers || {}
        );

        if (token) headers.set('X-CSRFToken', token);

        init = { ...init, headers };
      }
    }

    return originalFetch.call(this, input, init);
  };
})();

// Shared Toast Notifications
function showToast(msg, type = 'success') {
  let stack = document.getElementById('toastStack');
  if (!stack) {
    stack = document.createElement('div');
    stack.id = 'toastStack';
    stack.className = 'toast-stack';
    stack.setAttribute('aria-live', 'polite');
    document.body.appendChild(stack);
  }
  const t = document.createElement('div');
  t.className = `toast toast-${type}`;
  t.textContent = msg;
  stack.appendChild(t);
  requestAnimationFrame(() => t.classList.add('show'));
  setTimeout(() => {
    t.classList.remove('show');
    setTimeout(() => t.remove(), 220);
  }, 3200);
}

// Shared Modal Helpers
function openModal(id) {
  const el = document.getElementById(id);
  if (el) el.classList.add('active');
}

function closeModal(id) {
  if (id) {
    const el = document.getElementById(id);
    if (el) el.classList.remove('active');
    return;
  }
  document.querySelectorAll('.modal-overlay.active').forEach(el => el.classList.remove('active'));
}

document.addEventListener('click', function (e) {
  if (e.target.classList && e.target.classList.contains('modal-overlay')) {
    e.target.classList.remove('active');
  }
});

document.addEventListener('keydown', function (e) {
  if (e.key === 'Escape') {
    document.querySelectorAll('.modal-overlay.active').forEach(el => el.classList.remove('active'));
    const np = document.getElementById('notifPanel');
    if (np) np.classList.remove('active');
  }
});

// Skeleton helper
function renderSkeletonRows(count = 4) {
  return `<div class="skeleton-row">${Array.from({ length: count }, (_, i) =>
    `<div class="skeleton" style="width:${92 - (i % 3) * 14}%"></div>`
  ).join('')}</div>`;
}

// Crisp inline SVG icon library (18px, 1.5 stroke)
const _SVG_PATHS = {
  'graduation': '<path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/>',
  'dashboard':  '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
  'users':      '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
  'faculty':    '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
  'calendar':   '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
  'clipboard':  '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1"/><path d="M9 14l2 2 4-4"/>',
  'clock':      '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
  'chart':      '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
  'credit-card':'<rect x="2" y="5" width="20" height="14" rx="2"/><path d="M2 10h20"/>',
  'cpu':        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
  'megaphone':  '<path d="m3 11 18-5v12L3 13v-2z"/><path d="M11.6 16.8a3 3 0 1 1-5.8-1.6"/>',
  'logout':     '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/>',
  'book':       '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/>',
  'zap':        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
  'user':       '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
  'bell':       '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
  'menu':       '<line x1="4" y1="6" x2="20" y2="6"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="18" x2="20" y2="18"/>',
  'x':          '<path d="M18 6 6 18M6 6l12 12"/>',
  'plus':       '<path d="M12 5v14M5 12h14"/>',
  'edit':       '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/>',
  'trash':      '<polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
  'download':   '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
  'upload':     '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
  'check':      '<polyline points="20 6 9 17 4 12"/>',
  'alert':      '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
  'eye':        '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
  'eye-off':    '<path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/>',
  'shield':     '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
  'award':      '<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>',
  'target':     '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  'trending':   '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
  'sliders':    '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
  'history':    '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/>',
  'file':       '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
  'notes':      '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
};

function icon(name, size = 16) {
  const path = _SVG_PATHS[name] || _SVG_PATHS['file'];
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
}

// Inject icons declared with data-icon="name"
function hydrateIcons(root = document) {
  root.querySelectorAll('[data-icon]').forEach(el => {
    const size = parseInt(el.dataset.size || '16', 10);
    el.innerHTML = icon(el.dataset.icon, size);
  });
}

document.addEventListener('DOMContentLoaded', () => hydrateIcons());

// Lightweight SVG Chart Renderers
function renderSvgBarChart(container, items, opts = {}) {
  if (!container) return;
  if (!items || !items.length) {
    container.innerHTML = '<div class="empty-state">No chart data available</div>';
    return;
  }
  const maxVal = opts.max || Math.max(...items.map(i => Number(i.value) || 0), 1);
  const w = 520;
  const h = 210;
  const pad = { top: 16, right: 16, bottom: 38, left: 36 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  const slotW = innerW / items.length;
  const barW = Math.min(40, Math.max(16, slotW * 0.52));

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map(t => {
    const y = pad.top + innerH * (1 - t);
    const val = Math.round(maxVal * t);
    return `<line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" class="chart-grid-line"/>
            <text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" class="chart-axis-text">${val}${opts.suffix || ''}</text>`;
  }).join('');

  const bars = items.map((item, idx) => {
    const v = Number(item.value) || 0;
    const bh = Math.max(2, (v / maxVal) * innerH);
    const x = pad.left + idx * slotW + (slotW - barW) / 2;
    const y = pad.top + innerH - bh;
    const fill = item.color || 'var(--accent)';
    const lbl = escapeHtml(String(item.label).slice(0, 12));
    return `<g>
      <title>${escapeHtml(item.label)}: ${v}${opts.suffix || ''}</title>
      <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="4" fill="${fill}" opacity="0.9"></rect>
      <text x="${x + barW / 2}" y="${y - 5}" text-anchor="middle" class="chart-axis-text" fill="var(--text2)">${v}${opts.suffix || ''}</text>
      <text x="${x + barW / 2}" y="${h - 14}" text-anchor="middle" class="chart-axis-text">${lbl}</text>
    </g>`;
  }).join('');

  container.innerHTML = `<div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}" class="chart-svg" role="img" aria-label="${escapeHtml(opts.ariaLabel || 'Bar chart')}">${gridLines}${bars}</svg></div>`;
}

function renderSvgTrendChart(container, points, opts = {}) {
  if (!container) return;
  if (!points || points.length < 2) {
    container.innerHTML = '<div class="empty-state">Not enough data points to render trend.</div>';
    return;
  }
  const w = 540;
  const h = 210;
  const pad = { top: 18, right: 20, bottom: 34, left: 40 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  const maxVal = opts.max || 100;
  const minVal = opts.min || 0;
  const span = Math.max(maxVal - minVal, 1);

  const coords = points.map((pt, i) => {
    const x = pad.left + (i / (points.length - 1)) * innerW;
    const y = pad.top + innerH - ((Number(pt.value) - minVal) / span) * innerH;
    return { x, y, label: pt.label, value: pt.value };
  });

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map(t => {
    const y = pad.top + innerH * (1 - t);
    const val = Math.round(minVal + span * t);
    return `<line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" class="chart-grid-line"/>
            <text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" class="chart-axis-text">${val}${opts.suffix || ''}</text>`;
  }).join('');

  const linePath = coords.map((c, i) => `${i === 0 ? 'M' : 'L'}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${pad.top + innerH} L${coords[0].x.toFixed(1)},${pad.top + innerH} Z`;
  const stroke = opts.color || 'var(--accent2)';

  const dots = coords.map(c => `
    <g>
      <title>${escapeHtml(c.label)}: ${c.value}${opts.suffix || ''}</title>
      <circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4" fill="var(--bg2)" stroke="${stroke}" stroke-width="2"></circle>
      <text x="${c.x.toFixed(1)}" y="${h - 10}" text-anchor="middle" class="chart-axis-text">${escapeHtml(c.label)}</text>
    </g>
  `).join('');

  container.innerHTML = `<div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}" class="chart-svg" role="img" aria-label="${escapeHtml(opts.ariaLabel || 'Trend chart')}">
    ${gridLines}
    <path d="${areaPath}" fill="${stroke}" opacity="0.12"></path>
    <path d="${linePath}" fill="none" stroke="${stroke}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"></path>
    ${dots}
  </svg></div>`;
}

function renderSvgDonut(container, segments, opts = {}) {
  if (!container) return;
  const total = (segments || []).reduce((s, x) => s + (Number(x.value) || 0), 0);
  if (!total) {
    container.innerHTML = '<div class="empty-state">No distribution data</div>';
    return;
  }
  const size = 152;
  const cx = size / 2;
  const cy = size / 2;
  const r = 54;
  const circ = 2 * Math.PI * r;
  let offset = 0;

  const rings = segments.filter(s => s.value > 0).map(s => {
    const frac = s.value / total;
    const len = frac * circ;
    const seg = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${s.color}" stroke-width="14" stroke-dasharray="${len.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 ${cx} ${cy})"><title>${escapeHtml(s.label)}: ${s.value}</title></circle>`;
    offset += len;
    return seg;
  }).join('');

  const legend = segments.map(s => `
    <div class="chart-legend-item">
      <span class="legend-swatch" style="background:${s.color}"></span>
      <span>${escapeHtml(s.label)}</span>
      <strong class="mono">${s.value}</strong>
    </div>
  `).join('');

  container.innerHTML = `<div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap">
    <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" role="img" aria-label="${escapeHtml(opts.ariaLabel || 'Donut chart')}">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--bg3)" stroke-width="14"></circle>
      ${rings}
      <text x="${cx}" y="${cy - 2}" text-anchor="middle" fill="var(--text)" font-size="20" font-weight="600" font-family="var(--mono)">${total}</text>
      <text x="${cx}" y="${cy + 15}" text-anchor="middle" fill="var(--muted)" font-size="11">${escapeHtml(opts.centerLabel || 'Total')}</text>
    </svg>
    <div class="chart-legend" style="flex-direction:column;gap:8px;margin:0">${legend}</div>
  </div>`;
}
