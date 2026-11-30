import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { hierarchy, pack } from 'd3-hierarchy';
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUpRight, Check, CheckCheck, ChevronDown, Circle, CircleDot, Code2, ExternalLink, GitBranch, GitPullRequest, HelpCircle, Layers3, LayoutGrid, List, LoaderCircle, RefreshCw, Search, SlidersHorizontal, X } from 'lucide-react';
import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/inter/700.css';
import './styles.css';

const SESSION = 'https://devin-gtm.devinenterprise.com/sessions/8f37719d7ea745af8ea2b04cf4bdbafd';
const severityOrder = ['critical', 'high', 'medium', 'low'];
const severityNames = { critical: 'Critical', high: 'High', medium: 'Medium', low: 'Low' };
const statusNames = { open: 'Open', 'in-progress': 'In progress', fixed: 'Fixed' };
const colors = { critical: ['#112f77', '#234d9d'], high: ['#1d5bd3', '#4c88f5'], medium: ['#78aaf5', '#a6c9ff'], low: ['#d5e6ff', '#edf5ff'] };
const dateFormat = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short' });

function counts(issues) {
  return { open: issues.filter(i => i.status === 'open').length, progress: issues.filter(i => i.status === 'in-progress').length, fixed: issues.filter(i => i.status === 'fixed').length };
}
function cleanTitle(title) { return title.replace(/^(?:(?:\[[^\]]+\])\s*:?\s*)+/, ''); }
function familySeverity(issues) {
  const unresolved = issues.filter(i => i.status !== 'fixed');
  return severityOrder.find(s => (unresolved.length ? unresolved : issues).some(i => i.severity === s)) || 'low';
}
function Status({ status }) { return <span className={`status ${status}`}><span />{statusNames[status]}</span>; }
function Severity({ value }) { return <span className={`severity ${value}`}><i />{severityNames[value]}</span>; }
function OutLink({ href, children, className = '' }) { return <a href={href} target="_blank" rel="noreferrer" className={className}>{children}<ArrowUpRight size={14} aria-hidden="true" /></a>; }

function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [refreshing, setRefreshing] = useState(false);
  const [view, setView] = useState('map');
  const [family, setFamily] = useState(null);
  const [query, setQuery] = useState('');
  const [severity, setSeverity] = useState('all');
  const [arch, setArch] = useState('all');
  const [scope, setScope] = useState('unresolved');
  const [issueStatus, setIssueStatus] = useState('all');
  const [methodology, setMethodology] = useState(false);
  const [sort, setSort] = useState('severity');
  const searchRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch('/api/issues', { signal: controller.signal });
        if (!response.ok) throw new Error('Cannot load issue data.');
        setData(await response.json());
        setError('');
      } catch (e) { if (e.name !== 'AbortError') setError('Could not load GitHub data. Please try again.'); }
    }
    void load();
    const timer = setInterval(load, 60000);
    return () => { controller.abort(); clearInterval(timer); };
  }, []);

  async function refresh() {
    setRefreshing(true);
    try {
      const response = await fetch('/api/refresh', { method: 'POST' });
      if (!response.ok) throw new Error();
      setData(await response.json()); setError('');
    } catch { setError('Refresh unavailable. Your current snapshot is still visible.'); }
    finally { setRefreshing(false); }
  }

  const filtered = useMemo(() => (data?.issues || []).filter(i => {
    const haystack = `${i.number} ${i.title} ${i.labels.join(' ')} ${i.prs.map(p => `PR ${p.number}`).join(' ')}`.toLowerCase();
    return (!query || haystack.includes(query.toLowerCase().replace(/^#/, ''))) &&
      (severity === 'all' || i.severity === severity) &&
      (arch === 'all' || i.architectures.some(a => arch === 'gfx950' ? /gfx950|mi350|mi355/.test(a) : a === arch));
  }), [data, query, severity, arch]);

  const families = useMemo(() => (data?.families || []).map(f => {
    const issues = filtered.filter(i => i.family === f.id);
    const visible = issues.filter(i => scope === 'unresolved' ? i.status !== 'fixed' : i.status === 'fixed');
    return { ...f, issues, count: visible.length, severity: familySeverity(visible), counts: counts(issues) };
  }), [data, filtered, scope]);
  const summary = counts(data?.issues || []);
  const chosen = families.find(f => f.id === family);
  const selectedIssues = filtered.filter(i => !family || i.family === family);
  const selectedCounts = counts(selectedIssues);
  const listIssues = useMemo(() => selectedIssues.filter(i => issueStatus === 'all' || (issueStatus === 'unresolved' ? i.status !== 'fixed' : i.status === issueStatus)).sort((a, b) => sort === 'newest' ? b.number - a.number : severityOrder.indexOf(a.severity) - severityOrder.indexOf(b.severity) || b.number - a.number), [selectedIssues, issueStatus, sort]);

  function showIssues(status = 'unresolved', id = family) { setFamily(id); setIssueStatus(status); setView('issues'); }
  function reset() { setQuery(''); setSeverity('all'); setArch('all'); setFamily(null); setIssueStatus('all'); }

  return <>
    <header className="app-header">
      <a className="brand" href="/" aria-label="aiter Triton map home"><img src="/icon.svg" alt="" /><span>aiter <span className="brand-light">Triton map</span></span></a>
      <nav aria-label="Main navigation">
        <button className={view === 'map' ? 'active' : ''} onClick={() => setView('map')}><LayoutGrid size={16} />Kernel map</button>
        <button className={view === 'issues' ? 'active' : ''} onClick={() => { setView('issues'); setIssueStatus('unresolved'); }}><CircleDot size={16} />Issues</button>
        <button className={view === 'fixes' ? 'active' : ''} onClick={() => setView('fixes')}><GitPullRequest size={16} />Devin fixes<span className="nav-count">{data?.prs.length || 6}</span></button>
      </nav>
      <OutLink className="source-link" href="https://github.com/ROCm/aiter"><Code2 size={16} />ROCm / aiter</OutLink>
    </header>

    <main>
      <div className="intro">
        <div><div className="eyebrow"><span className="live-dot" />TRITON / GLUON <span className="slash">/</span> ISSUE INTELLIGENCE</div>
          <h1>See the work. Find the focus.</h1>
          <p>Every open Triton issue, mapped to the kernels that matter.</p></div>
        <button className="quiet-button methodology" onClick={() => setMethodology(true)}><HelpCircle size={16} />How to read this map</button>
      </div>

      {data && <>
        <section className="metrics" aria-label="Repository overview">
          <button className="metric" onClick={() => showIssues('unresolved', null)}><div className="metric-label">Open upstream<CircleDot size={16} /></div><div className="metric-value">{summary.open + summary.progress}<span className="metric-detail">issues to resolve</span></div><div className="metric-foot">Across {data.families.filter(f => data.issues.some(i => i.family === f.id && i.status !== 'fixed')).length} kernel families</div></button>
          <button className="metric" onClick={() => showIssues('in-progress', null)}><div className="metric-label">In progress<GitBranch size={16} /></div><div className="metric-value">{summary.progress}<span className="mini-pill">Active work</span></div><div className="metric-foot">Open PR or work-in-progress label</div></button>
          <button className="metric" onClick={() => showIssues('fixed', null)}><div className="metric-label">Fixed history<CheckCheck size={17} /></div><div className="metric-value">{summary.fixed}<span className="metric-detail">closed as completed</span></div><div className="metric-foot">Upstream GitHub status, not fork merges</div></button>
          <button className="metric fixes-metric" onClick={() => setView('fixes')}><div className="metric-label">Devin contributions<GitPullRequest size={16} /></div><div className="metric-value">{data.prs.length}<ArrowUpRight size={24} /></div><div className="metric-foot">5 linked issues + 1 split-K follow-up</div></button>
        </section>

        <section className="toolbar" aria-label="Filter issues">
          <label className="search-field"><Search size={17} /><input ref={searchRef} value={query} onChange={e => setQuery(e.target.value)} placeholder="Search issues, kernels or issue #…" aria-label="Search issues" />{query && <button aria-label="Clear search" onClick={() => setQuery('')}><X size={14} /></button>}</label>
          <div className="select-wrap"><SlidersHorizontal size={15} /><select value={severity} onChange={e => setSeverity(e.target.value)} aria-label="Filter by severity"><option value="all">All severities</option>{severityOrder.map(s => <option key={s} value={s}>{severityNames[s]}</option>)}</select><ChevronDown size={13} /></div>
          <div className="select-wrap arch-select"><Layers3 size={15} /><select value={arch} onChange={e => setArch(e.target.value)} aria-label="Filter by architecture"><option value="all">All architectures</option><option value="gfx950">MI350X / MI355X</option><option value="gfx942">gfx942</option><option value="gfx1250">gfx1250</option><option value="gfx1201">gfx1201</option><option value="gfx1100">gfx1100</option></select><ChevronDown size={13} /></div>
          {(query || severity !== 'all' || arch !== 'all') && <button className="reset-button" onClick={reset}>Reset</button>}
          <div className="toolbar-spacer" /><button className="quiet-button refresh" disabled={refreshing} onClick={refresh}><RefreshCw size={15} className={refreshing ? 'spin' : ''} />{refreshing ? 'Syncing…' : 'Refresh data'}</button>
        </section>

        {(error || data.refreshError) && <div className="error-banner" role="status">{error || data.refreshError}</div>}
        {Date.now() - Date.parse(data.updatedAt) > 60 * 60 * 1000 && <div className="error-banner">This snapshot is over an hour old. Refresh to check for changes.</div>}

        {view === 'map' && <div className="workspace">
          <section className="chart-card">
            <div className="section-header"><div><h2>Kernel landscape <span className="section-count">{families.filter(f => f.count > 0).length} families</span></h2><p>Circle area = issue count. Color = highest severity in each family.</p></div><div className="segmented" aria-label="Map scope"><button className={scope === 'unresolved' ? 'active' : ''} onClick={() => setScope('unresolved')}>Open upstream</button><button className={scope === 'fixed' ? 'active' : ''} onClick={() => setScope('fixed')}>Fixed history</button></div></div>
            <BubbleMap families={families} selected={family} onSelect={setFamily} scope={scope} />
            <div className="chart-footer"><div className="legend"><span>SEVERITY <button aria-label="Explain severity" onClick={() => setMethodology(true)}><HelpCircle size={12} /></button></span>{severityOrder.map(s => <button key={s} className={severity === s ? 'chosen' : ''} onClick={() => setSeverity(severity === s ? 'all' : s)}><i style={{ background: colors[s][0] }} />{severityNames[s]}</button>)}</div><span className="chart-hint">Select a family to explore <ArrowUpRight size={13} /></span></div>
          </section>

          <aside className="detail-card" aria-label="Kernel family details" aria-live="polite">
            <div className="detail-top"><span className="eyebrow small">{chosen ? 'SELECTED KERNEL FAMILY' : 'YOUR NEXT DEEP DIVE'}</span>{chosen && <button className="icon-button" aria-label="Clear selected family" onClick={() => setFamily(null)}><X size={16} /></button>}</div>
            <div className="family-heading"><div className="family-icon"><Layers3 size={23} /></div><h2>{chosen?.name || 'All kernel families'}</h2></div>
            <p className="detail-description">{chosen?.description || 'Explore a family to see its issues, active fixes and progress in one place.'}</p>
            <div className="status-overview">{[['open', 'Open', selectedCounts.open], ['in-progress', 'In progress', selectedCounts.progress], ['fixed', 'Fixed', selectedCounts.fixed]].map(([s, label, value]) => <button key={s} onClick={() => showIssues(s)}><span className={`status-dot ${s}`} /><strong>{value}</strong><span>{label}</span><ArrowRight size={13} /></button>)}</div>
            <div className="detail-divider" />
            <div className="detail-list-heading"><h3>{chosen ? 'Issues to watch' : 'Largest open families'}</h3><span>{chosen ? 'By severity' : 'Open issues'}</span></div>
            {chosen ? <div className="preview-issues">{selectedIssues.filter(i => i.status !== 'fixed').sort((a, b) => severityOrder.indexOf(a.severity) - severityOrder.indexOf(b.severity) || b.number - a.number).slice(0, 3).map(i => <button key={i.number} onClick={() => { setQuery(String(i.number)); showIssues('unresolved'); }}><span className="preview-meta"><span>#{i.number}</span><Severity value={i.severity} /></span><span className="preview-title">{cleanTitle(i.title)}</span>{i.prs.length > 0 && <span className="preview-pr"><GitPullRequest size={12} />Devin fix available</span>}</button>)}{selectedIssues.every(i => i.status === 'fixed') && <p className="empty-small">No open issues match these filters.</p>}</div> : <div className="family-ranks">{families.filter(f => f.counts.open + f.counts.progress > 0).sort((a, b) => b.counts.open + b.counts.progress - a.counts.open - a.counts.progress).slice(0, 4).map((f, index) => <button key={f.id} onClick={() => setFamily(f.id)}><span className="rank-number">0{index + 1}</span><span>{f.name}</span><b>{f.counts.open + f.counts.progress}</b><ArrowUpRight size={13} /></button>)}</div>}
            <button className="primary-button browse-button" onClick={() => showIssues(scope === 'fixed' ? 'fixed' : 'unresolved')}>Explore {chosen ? 'family' : 'all'} issues<ArrowRight size={16} /></button>
            <div className="fix-callout"><div className="fix-callout-icon"><GitPullRequest size={17} /></div><div><strong>{chosen ? data.prs.filter(p => p.family === chosen.id || selectedIssues.some(i => i.prs.some(pr => pr.number === p.number))).length : data.prs.length} Devin pull requests</strong><span>Fixes are linked back to their issues.</span></div><button aria-label="View Devin pull requests" onClick={() => setView('fixes')}><ArrowUpRight size={17} /></button></div>
          </aside>
        </div>}

        {view === 'issues' && <section className="issues-card">
          <div className="issue-heading"><div><div className="breadcrumb"><button onClick={() => setView('map')}><ArrowLeft size={13} />Kernel map</button><span>/</span>{chosen?.name || 'All kernel families'}{chosen && <button aria-label="Clear family filter" onClick={() => setFamily(null)}><X size={13} /></button>}</div><h2>{chosen ? `${chosen.name} issues` : 'Issue explorer'}<span className="section-count">{listIssues.length} issues</span></h2><p>Open upstream issues and completed history, with linked Devin fixes.</p></div><label className="sort-select">Sort by <select aria-label="Sort issues" value={sort} onChange={e => setSort(e.target.value)}><option value="severity">Severity</option><option value="newest">Newest first</option></select><ArrowDown size={13} /></label></div>
          <div className="issue-tabs" aria-label="Issue status">{[['all', 'All', selectedIssues.length], ['unresolved', 'Open upstream', selectedCounts.open + selectedCounts.progress], ['open', 'Open', selectedCounts.open], ['in-progress', 'In progress', selectedCounts.progress], ['fixed', 'Fixed', selectedCounts.fixed]].map(([s, label, n]) => <button key={s} className={issueStatus === s ? 'active' : ''} onClick={() => setIssueStatus(s)}>{label}<span>{n}</span></button>)}</div>
          <div className="table-wrap"><table><thead><tr><th className="issue-column">Issue</th><th>Kernel family</th><th>Severity</th><th>Status</th><th>Devin PR</th></tr></thead><tbody>{listIssues.map(i => <tr key={i.number}><td><OutLink href={i.url} className="issue-title"><span><small>#{i.number}</small>{cleanTitle(i.title)}</span></OutLink><span className="issue-date">Updated {new Date(i.updatedAt).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })} · {i.relevance}</span></td><td><button className="family-chip" onClick={() => setFamily(i.family)}>{data.families.find(f => f.id === i.family)?.name}</button></td><td><Severity value={i.severity} /></td><td><Status status={i.status} /></td><td>{i.prs.length ? i.prs.map(p => <OutLink key={p.number} href={p.url} className="pr-link"><GitPullRequest size={13} />PR {p.number}<span className="sr-only">{p.state.toLowerCase()}</span></OutLink>) : <span className="muted-dash">—</span>}</td></tr>)}</tbody></table></div>
          {!listIssues.length && <EmptyState onReset={() => { reset(); setIssueStatus('all'); }} />}
          <div className="table-footer">Showing {listIssues.length} issues · Status and severity definitions are available in <button onClick={() => setMethodology(true)}>map methodology</button>.</div>
        </section>}

        {view === 'fixes' && <section className="fixes-card"><div className="issue-heading"><div><div className="eyebrow small">FROM DISCOVERY TO FIX</div><h2>Devin contributions <span className="section-count">{data.prs.length} pull requests</span></h2><p>Five upstream issues. One follow-up. All changes live in the cog-tech-vert/aiter fork.</p></div><div className="fixes-symbol"><GitPullRequest size={32} /></div></div><div className="fixes-notice"><HelpCircle size={16} /><span>A proposed fix is not a resolved upstream issue. Open fork PRs stay <strong>in progress</strong>; fixed history follows upstream GitHub closure.</span></div><div className="pr-grid">{data.prs.map(p => {
          const issue = data.issues.find(i => i.number === p.issueNumber);
          return <article key={p.number} className="pr-card"><div className="pr-card-top"><span><GitPullRequest size={17} />PR {p.number}</span><span className={`pr-state ${p.state.toLowerCase()}`}>{p.state === 'MERGED' ? 'Merged in fork' : p.state === 'CLOSED' ? 'Closed, not merged' : 'Open in fork'}</span></div><OutLink href={p.url} className="pr-card-title">{cleanTitle(p.title)}</OutLink><div className="pr-card-family"><Layers3 size={13} />{data.families.find(f => f.id === (issue?.family || p.family))?.name}</div><div className="pr-card-bottom">{issue ? <OutLink href={issue.url}>Upstream issue {issue.number}</OutLink> : <span><GitBranch size={13} />Split-K follow-up · no separate issue</span>}</div></article>;
        })}</div></section>}

        <footer className="page-footer"><div><span className="live-dot" />GitHub snapshot <span className="footer-divider">·</span><time dateTime={data.updatedAt}>{dateFormat.format(new Date(data.updatedAt))}</time><span className="footer-divider">·</span>Auto-refreshes every 15 min</div><a href={SESSION} target="_blank" rel="noreferrer">Built with Devin <span>↗</span></a></footer>
        <div className="scope-note">Scope: Triton or Gluon in issue labels, titles or descriptions. Includes cross-backend reports. Severity and kernel family are inferred. <button onClick={() => setMethodology(true)}>View methodology <ArrowUpRight size={11} /></button></div>
      </>}
      {!data && <div className="loading-state">{error ? <><p>{error}</p><button className="primary-button" onClick={() => location.reload()}>Try again</button></> : <><LoaderCircle className="spin" size={25} /><p>Mapping the Triton landscape…</p></>}</div>}
    </main>
    {methodology && <Methodology data={data} onClose={() => setMethodology(false)} />}
  </>;
}

function BubbleMap({ families, selected, onSelect, scope }) {
  const [hovered, setHovered] = useState(null);
  const nodes = useMemo(() => {
    const visible = families.filter(f => f.count > 0).sort((a, b) => b.count - a.count || a.id.localeCompare(b.id));
    if (!visible.length) return [];
    return pack().size([850, 505]).padding(10)(hierarchy({ children: visible }).sum(d => d.count || 0)).leaves();
  }, [families]);
  const total = families.reduce((n, f) => n + f.count, 0);
  return <div className="bubble-container">
    <div className="map-annotation"><span>{String(total).padStart(2, '0')}</span> {scope === 'fixed' ? 'completed issues' : 'open upstream issues'}<small>{scope === 'fixed' ? 'Historical view' : 'Includes work in progress'}</small></div>
    {nodes.length ? <svg className="bubble-svg" viewBox="0 0 850 505" role="group" aria-label="Kernel family bubble chart">
      <defs>{severityOrder.map(s => <radialGradient key={s} id={`gradient-${s}`} cx="32%" cy="22%" r="90%"><stop offset="0%" stopColor={colors[s][1]} /><stop offset="100%" stopColor={colors[s][0]} /></radialGradient>)}</defs>
      {nodes.map(node => {
        const f = node.data;
        const light = f.severity === 'low' || f.severity === 'medium';
        const focused = f.id === selected;
        const active = hovered === f.id || focused;
        const r = node.r;
        let label = r < 65 ? (f.short || f.name) : f.name;
        const labelLines = label.length > 15 ? label.split(' ') : [label];
        return <g key={f.id} className={`bubble ${focused ? 'selected' : ''} ${selected && !focused ? 'not-selected' : ''}`} role="button" tabIndex={0} aria-pressed={focused} aria-label={`${f.name}, ${f.count} ${scope === 'fixed' ? 'fixed' : 'open'} issues, ${f.severity} severity. Select family.`} transform={`translate(${node.x}, ${node.y})`} onClick={() => onSelect(focused ? null : f.id)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(focused ? null : f.id); } }} onMouseEnter={() => setHovered(f.id)} onMouseLeave={() => setHovered(null)}>
          <title>{f.name}: {f.count} issues. Highest inferred severity: {f.severity}.</title>
          <circle className="bubble-ring" r={r + 4} fill="none" stroke={active ? '#155eef' : 'transparent'} strokeWidth="1.5" />
          <circle className="bubble-fill" r={r} fill={`url(#gradient-${f.severity})`} stroke={light ? '#bdd6fa' : '#ffffff'} strokeWidth="1" />
          <text textAnchor="middle" fill={light ? '#153d75' : '#ffffff'} style={{ pointerEvents: 'none' }}>
            <tspan x="0" y={r < 40 ? '-4' : '-9'} className="bubble-number" fontSize={Math.max(20, Math.min(48, r * .44))}>{f.count}</tspan>
            {labelLines.map((line, index) => <tspan key={index} x="0" y={(r < 40 ? 14 : 14) + index * 15} fontWeight="500" fontSize={Math.max(9, Math.min(14, r * .21))}>{line}</tspan>)}
          </text>
          {focused && <g transform={`translate(${r * .55}, ${-r * .7})`}><circle r="11" fill="#fff" stroke="#155eef" strokeWidth="1.5" /><path d="M-4 0 L-1 3 L5 -3" fill="none" stroke="#155eef" strokeWidth="1.7" /></g>}
        </g>;
      })}
    </svg> : <EmptyState />}
    <span className="map-corner"><span />FAMILY VIEW <span className="corner-dot">·</span> {scope === 'fixed' ? 'COMPLETED' : 'OPEN WORK'}</span>
  </div>;
}

function EmptyState({ onReset }) {
  return <div className="empty-state"><Search size={26} /><h3>No matching issues</h3><p>Try another kernel, issue number or filter.</p>{onReset && <button className="quiet-button" onClick={onReset}>Clear filters<ArrowRight size={14} /></button>}</div>;
}

function Methodology({ data, onClose }) {
  const closeRef = useRef(null);
  const dialogRef = useRef(null);
  useEffect(() => {
    const previous = document.activeElement;
    closeRef.current?.focus();
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    function key(e) {
      if (e.key === 'Escape') onClose();
      if (e.key === 'Tab') {
        const focusable = [...dialogRef.current.querySelectorAll('button, a[href]')];
        if (e.shiftKey && document.activeElement === focusable[0]) { e.preventDefault(); focusable.at(-1).focus(); }
        if (!e.shiftKey && document.activeElement === focusable.at(-1)) { e.preventDefault(); focusable[0].focus(); }
      }
    }
    document.addEventListener('keydown', key);
    return () => { document.body.style.overflow = previousOverflow; document.removeEventListener('keydown', key); previous?.focus(); };
  }, [onClose]);
  return <div className="modal-backdrop" onClick={e => { if (e.target === e.currentTarget) onClose(); }}><section className="modal" ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby="method-title"><div className="modal-heading"><div><div className="eyebrow small">TRANSPARENT BY DESIGN</div><h2 id="method-title">How to read the map</h2></div><button ref={closeRef} className="icon-button" aria-label="Close methodology" onClick={onClose}><X size={19} /></button></div><div className="method-sections">
    <section><span className="method-number">01</span><div><h3>Complete within a visible scope</h3><p>We scan every GitHub issue in ROCm/aiter, then include any with “Triton” or “Gluon” in its labels, title or description. This intentionally includes cross-backend reports and infrastructure, not just kernel bugs. Untagged issues without either term cannot be identified automatically.</p>{data && <p className="method-fact">{data.scannedIssues} issues scanned · {data.issues.filter(i => i.state === 'OPEN').length} open matches · {data.excludedClosed} closed-as-duplicate or not-planned matches excluded.</p>}</div></section>
    <section><span className="method-number">02</span><div><h3>Area is count. Color is inferred severity.</h3><p>Each issue belongs to one primary family, inferred from its title, with kernel paths as a fallback. Circle area is proportional to the selected scope’s issue count. Filters recalculate the chart; the overview totals remain repository-wide.</p><p>Severity is an automated triage signal, not an upstream severity label or a verified impact assessment. Explicit priority labels win. Memory faults, hangs and corruption signal critical; incorrect results or broken execution signal high; performance or uncertain impact is medium; feature work, documentation and maintenance are low. Each family takes its highest visible severity. The darkest bubble may reflect one issue.</p></div></section>
    <section><span className="method-number">03</span><div><h3>Three distinct states, no inflated wins</h3><p><strong>Open:</strong> upstream issue is open, with no tracked active fix. <strong>In progress:</strong> upstream is open and has an open linked Devin PR or an explicit work-in-progress label. Assignment alone is not progress. Other upstream PRs are not automatically tracked.</p><p><strong>Fixed:</strong> upstream GitHub issue was closed with the “completed” reason. This is reported status, not independent validation. A merged fork PR does not make an upstream issue fixed. Open upstream includes both open and in-progress issues.</p></div></section>
    <section><span className="method-number">04</span><div><h3>Real issues, real pull requests</h3><p>Five issue-to-PR links are explicitly mapped to Devin’s fixes in cog-tech-vert/aiter. PR 8 is a separate split-K follow-up in GEMM, not an extra upstream issue. Data refreshes server-side every 15 minutes and on demand, with a one-minute cooldown. If GitHub is unavailable, the last successful timestamped snapshot stays visible.</p></div></section>
  </div><button className="primary-button" onClick={onClose}>Got it<Check size={15} /></button></section></div>;
}

createRoot(document.getElementById('root')).render(<App />);
