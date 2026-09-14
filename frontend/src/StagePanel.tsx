import { type Stage, stageLabel } from './types';

export default function StagePanel({ stage, index, onClose }: { stage: Stage; index: number; onClose: () => void }) {
  return <aside className="panel" aria-label={`Détails du stage ${index + 1}`}>
    <header className="panel-header"><div><small>{stage.stage_name}</small><h2>Stage {index + 1}</h2></div>
      <button onClick={onClose} aria-label="Fermer le panneau">×</button></header>
    <p>{stageLabel(stage)}</p>
    <h3>Objectif</h3><p>{stage.goal_description ?? 'Description non enregistrée.'}</p>
    {stage.request_type && <p className="muted">Requête : {stage.request_type}</p>}
    {stage.text_only && <p>{stage.allow_tools_before_answer ? 'Outils autorisés avant la réponse.' : 'Réponse textuelle sans outils.'}</p>}
    <h3>Budget d’appels outils</h3>
    <p>Cible : {stage.target_tool_calls ?? 'Non renseignée'} · Maximum : {stage.max_tool_calls ?? 'Non renseigné'}</p>
  </aside>;
}
