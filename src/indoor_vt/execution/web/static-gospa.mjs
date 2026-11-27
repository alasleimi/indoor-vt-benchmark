// Metric-only overlay for immutable saved outcome files.
export function applyGospaMetrics(result, saved) {
  if (!saved) return result;
  for (const {index, by_ap} of saved.cases) {
    const record = result.cases[index];
    if (record?.kind !== 'sources') throw Error('GOSPA snapshot case differs from the saved result');
    for (const [ap, metrics] of Object.entries(by_ap))
      Object.assign(record.maps[ap].metrics, metrics);
  }
  result.receipt.source_metrics_by_ap ||= {};
  for (const [ap, metrics] of Object.entries(saved.source_metrics_by_ap))
    Object.assign(result.receipt.source_metrics_by_ap[ap] ||= {}, metrics);
  return result;
}
