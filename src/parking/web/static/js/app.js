// Dashboard polling and keyboard shortcuts

// ─── Dashboard Status Polling ──────────────────────────────────────

function updateDashboard() {
    fetch('/api/status')
        .then(r => r.json())
        .then(data => {
            for (const [name, proc] of Object.entries(data.processes)) {
                const card = document.getElementById(name + '-status');
                if (!card) continue;
                const badge = card.querySelector('.status-badge');
                badge.textContent = proc.stale ? 'Not running' : proc.status;
                badge.className = 'status-badge ' + (proc.stale ? 'stopped' : proc.status);
            }
            const db = data.database || {};
            const el = (id) => document.getElementById(id);
            if (el('total-detections')) el('total-detections').textContent = db.total_detections || 0;
            if (el('unlabeled-count')) el('unlabeled-count').textContent = db.unlabeled || 0;
            if (el('disk-free') && data.disk) el('disk-free').textContent = data.disk.free_gb || '--';
        })
        .catch(() => {}); // Silently fail if server unreachable
}

// Poll every 5 seconds on dashboard page
if (document.getElementById('status-container')) {
    updateDashboard();
    setInterval(updateDashboard, 5000);
}

// ─── Detection Detail Keyboard Shortcuts ───────────────────────────

function setLabel(btn, label) {
    const id = document.getElementById('label-controls')?.dataset.id;
    if (!id) return;

    fetch(`/api/detections/${id}`, {
        method: 'PATCH',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({label: label})
    }).then(() => {
        // Update button states
        document.querySelectorAll('.label-buttons .btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
    });
}

document.addEventListener('keydown', (e) => {
    // Only on detection detail page
    if (!document.getElementById('label-controls')) return;
    // Don't capture when typing in inputs
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

    const id = document.getElementById('label-controls').dataset.id;

    switch(e.key) {
        case 't': {
            const btn = document.querySelector('.btn-tp');
            if (btn) setLabel(btn, 'tp');
            break;
        }
        case 'f': {
            const btn = document.querySelector('.btn-fp');
            if (btn) setLabel(btn, 'fp');
            break;
        }
        case 'u': {
            const btn = document.querySelector('.btn-uncertain');
            if (btn) setLabel(btn, 'uncertain');
            break;
        }
        case 'j':
        case 'n': {
            // Next (older) detection
            const nextLink = document.querySelector('.detail-nav a[href*="detections/"]:last-child');
            if (nextLink && nextLink.textContent.includes('Older')) nextLink.click();
            break;
        }
        case 'k':
        case 'p': {
            // Previous (newer) detection
            const prevLink = document.querySelector('.detail-nav a[href*="detections/"]:first-child');
            if (prevLink && prevLink.textContent.includes('Newer')) prevLink.click();
            break;
        }
    }
});
