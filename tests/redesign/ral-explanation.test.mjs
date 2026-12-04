import {readFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
const root = new URL('../../src/indoor_vt/execution/web/', import.meta.url);
const code = (await readFile(new URL('ral-explanation.js', root), 'utf8'))
  .replace("'/vendor/katex/katex.mjs'", JSON.stringify(new URL('vendor/katex/katex.mjs', root).href));
const module = await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
for (const registered_kind of ['vt','ral','ral_lea','map','map_lea']) {
  const html = module.starRALExplanation({registered_kind});
  assert.ok(html.includes('katex'));
  assert.ok(!html.includes('katex-error'));
  if (registered_kind.startsWith('ral')) assert.ok(html.includes('visibility α = 0'));
}
console.log('All five method explanations render valid formulas.');
for (const registered_kind of ['full','constant']) {
  const html = module.rangeBaselineExplanation({registered_kind},
    {parameters:{ral:{effective_scale_m:0.224162}}});
  assert.ok(html.includes('katex') && !html.includes('katex-error'));
  if (registered_kind==='full') assert.ok(html.includes('four times'));
  else assert.ok(html.includes('0.224162') && html.includes('fixed 5 cm'));
}
console.log('Both saved localisation baseline explanations render valid formulas.');
