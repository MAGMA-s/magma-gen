import { useEffect, useState } from 'react';
import { Section, StructuredValue } from './Sections';
import { stageLabel, type Stage, statusLabels, type GraphNode, type NodeDetail } from './types';

export default function NodePanel({ node, runId, stage, onClose }: { node: GraphNode; stage?: Stage; runId: string; onClose: () => void }) {
  const [detail, setDetail] = useState<NodeDetail | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    fetch(`/api/runs/${encodeURIComponent(runId)}/nodes/${node.id}`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error('Impossible de charger ce nœud'); return response.json(); })
      .then(setDetail).catch(error => { if (!controller.signal.aborted) setError(String(error)); });
    return () => controller.abort();
  }, [runId, node.id, node.revision]);
  return <aside className="panel" aria-label={`Détails du nœud ${node.id}`}>
    <header className="panel-header"><div><small>{node.origin}</small><h2>Nœud {node.id}</h2></div><button onClick={onClose} aria-label="Fermer le panneau">×</button></header>
    <div className={`badge ${node.status}`}>{statusLabels[node.status] ?? node.status}</div>
    <p className="muted">{node.stage_id == null ? "Stage non enregistré dans cet export" : `Stage ${node.stage_id + 1}${stage ? ` · ${stageLabel(stage)}` : ""}`}</p>
    {error && <p role="alert">{error}</p>}
    {detail?.id === node.id ? <>
      <section className="section">
        <h3>Instruction</h3>
        <div className="section-content"><StructuredValue value={detail.input.instruction} /></div>
      </section>
      <section className="section">
        <h3>Output</h3>
        <div className="section-content"><StructuredValue value={detail.output} /></div>
      </section>
      <Section title="Autres éléments d’entrée" value={Object.fromEntries(Object.entries(detail.input).filter(([key]) => key !== 'instruction'))} />
      <Section title="Erreur" value={detail.error} />
      <Section title="Coaching" value={{...detail.coaching, attempts: detail.coaching_attempt_ids, source: detail.coaching_source}} />
      {detail.internal_steps.map((step, index) => <Section key={step.id ?? index} title={`${index + 1} · ${step.component} · ${step.origin}`} open>
        <Section title="Prompt complet" value={step.full_prompt} />
        <Section title="Éléments d’entrée" value={step.input_elements} />
        <Section title="Sortie brute" value={step.output_raw} />
      </Section>)}
    </> : <p className="muted">Chargement…</p>}
  </aside>;
}
