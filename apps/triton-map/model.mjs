export const FAMILIES = [
  { id: 'attention', name: 'Attention', description: 'MHA, MLA, paged and unified attention', match: /attention|\bmla\b|\bmha\b|fmha|mqa|flash.attn|paged.decode|pa_decode|paged.mxfp4/ },
  { id: 'moe', name: 'Mixture of experts', short: 'MoE', description: 'Expert routing, grouped kernels and fused MoE', match: /\bmoe\b|fused_moe|moe_|expert|topk|top_k|swiglu/ },
  { id: 'quantization', name: 'Quantization', description: 'FP8, MXFP4, scales and fused quantization', match: /quant|dequant/ },
  { id: 'gemm', name: 'GEMM', description: 'Matrix multiplication, block scaling and split-K', match: /gemm|\bbmm\b|matmul|matrix.mult|lora/ },
  { id: 'normalization', name: 'Normalization', description: 'RMSNorm, LayerNorm and residual fusion', match: /norm|residual/ },
  { id: 'softmax', name: 'Softmax & loss', short: 'Softmax', description: 'Softmax, cross entropy and reductions', match: /softmax|entropy|\bloss\b|reduction/ },
  { id: 'rope', name: 'Rotary embeddings', short: 'RoPE', description: 'Rotary position embeddings and Q/K transforms', match: /rope|rotary/ },
  { id: 'sequence', name: 'Sequence & conv', short: 'Sequence', description: 'Mamba, state updates, KDA and convolution', match: /mamba|\bssu\b|\bkda\b|conv|state.update|causal_conv/ },
  { id: 'infrastructure', name: 'Infrastructure', short: 'Infrastructure', description: 'Builds, CI, testing, tuning and developer tools', match: /\bci\b|\[ci|test|build|install|import|config|benchmark|bench_|arch_info|nightly|wrapper|api|roadmap|rfc|upstream|dirs|support|compile|device.check/ },
  { id: 'other', name: 'Other kernels', short: 'Other', description: 'Cross-cutting and uncategorized Triton work' },
];

export function relevance(issue) {
  const labels = issue.labels.map(l => l.name).join(' ');
  if (/triton|gluon/i.test(labels)) return 'Triton/Gluon label';
  if (/triton|gluon/i.test(issue.title)) return 'Triton/Gluon in title';
  if (/triton|gluon/i.test(issue.body || '')) return 'Triton/Gluon in body';
  return null;
}

export function familyFor(issue) {
  const title = issue.title.toLowerCase();
  // The title is the primary signal. Only use explicit kernel source paths as a fallback.
  return (FAMILIES.find(f => f.match?.test(title)) ||
    FAMILIES.find(f => f.match?.test(((issue.body || '').match(/(?:aiter\/ops\/triton|triton_tests)\/[^\s`<)]+/g) || []).join(' ').toLowerCase())) ||
    FAMILIES.at(-1)).id;
}

export function severityFor(issue) {
  const labels = issue.labels.map(l => l.name).join(' ').toLowerCase();
  const title = issue.title.toLowerCase();
  if (/critical|p0|severity.?1/.test(labels)) return 'critical';
  if (/high.priority|p1/.test(labels)) return 'high';
  if (/hang|never (?:completes|finishes)|memory.access.fault|page.fault|out.of.bounds|segfault|sigabrt|gpu.fault|corrupt|writes? past|overrun/.test(title)) return 'critical';
  if (/wrong|nan\b|crash|incorrect|truncat|unwritten|stale|undefined|nondetermin|garbage|inf\/|fails|fail\b|abort|bug|omit|drops?|double.count|masked|padded.segment|scale|different|break|not.*reproducible/.test(title) || /\bbug\b/.test(labels)) return 'high';
  if (/feature|rfc|documentation|roadmap|\badd\b|support|backup|create|consolidat|re.design|merg|remove|decouple|move|how to|ramp.up/.test(title) || /enhancement/.test(labels)) return 'low';
  return 'medium';
}

// Explicit links: a fork PR is not evidence that an upstream issue is fixed.
export const PR_ISSUES = { 3: 8137, 4: 8143, 5: 8144, 6: 8142, 7: 8135 };

export function buildSnapshot(rawIssues, rawPrs, now = new Date().toISOString()) {
  const prs = rawPrs.filter(p => p.number >= 3 && p.number <= 8).map(p => ({
    number: p.number, title: p.title, url: p.url, state: p.state,
    issueNumber: PR_ISSUES[p.number] || null, family: p.number === 8 ? 'gemm' : null,
    note: p.number === 8 ? 'Split-K follow-up discovered while fixing upstream issue 8135. No separate upstream issue.' : null,
  }));
  const relevant = rawIssues.filter(relevance);
  const excludedClosed = relevant.filter(i => i.state === 'CLOSED' && i.stateReason !== 'COMPLETED').length;
  const issues = relevant.filter(i => i.state === 'OPEN' || i.stateReason === 'COMPLETED').map(i => {
    const linkedPrs = prs.filter(p => p.issueNumber === i.number);
    const inProgress = linkedPrs.some(p => p.state === 'OPEN') || i.labels.some(l => l.name === 'work-in-progress');
    return {
      number: i.number, title: i.title, url: i.url,
      state: i.state, status: i.state === 'CLOSED' ? 'fixed' : inProgress ? 'in-progress' : 'open',
      family: familyFor(i), severity: severityFor(i), relevance: relevance(i),
      labels: i.labels.map(l => l.name), assignees: i.assignees.map(a => a.login),
      updatedAt: i.updatedAt, closedAt: i.closedAt, prs: linkedPrs,
      architectures: [...new Set((i.title + ' ' + (i.body || '')).match(/gfx\d{3,4}|MI3(?:00|50|55)[XP]?/gi) || [])].map(a => a.toLowerCase()),
    };
  });
  return {
    updatedAt: now, source: 'ROCm/aiter', scannedIssues: rawIssues.length,
    excludedClosed, families: FAMILIES.map(({ match, ...f }) => f), prs, issues,
  };
}
