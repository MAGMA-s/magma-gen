import { useRef, useState } from 'react';
import { StructuredValue } from './Sections';
import { CommandRejected, sendCommand, type Command, type Decision } from './control';
import type { NodeDetail } from './types';

interface ToolDraft { robot: string; name: string; arguments: string }

export default function CoachPanel({ detail, runId, sessionId }: {
  detail: NodeDetail; runId: string; sessionId: string;
}) {
  const original = detail.output as unknown as Decision | null;
  const [kind, setKind] = useState<'say' | 'tools'>(original?.tool_calls?.length ? 'tools' : 'say');
  const [say, setSay] = useState(original?.say ?? '');
  const [tools, setTools] = useState<ToolDraft[]>(original?.tool_calls?.length
    ? original.tool_calls.map(call => ({ robot: call.target_robot_name, name: call.name, arguments: JSON.stringify(call.arguments, null, 2) }))
    : [{ robot: '', name: '', arguments: '{}' }]);
  const [reason, setReason] = useState('');
  const [expected, setExpected] = useState('');
  const [editing, setEditing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [message, setMessage] = useState('');
  const attempted = useRef<Command | null>(null);
  const eligible = detail.execution_finished && detail.kind === 'agent'
    && detail.response_status === 'completed' && Object.keys(detail.execution).length > 0;

  async function submit() {
    setMessage('');
    try {
      const decision: Decision = { say: kind === 'say' ? say.trim() : '', tool_calls: [] };
      if (!reason.trim() || !expected.trim()) throw new Error('Le diagnostic et la décision attendue sont obligatoires.');
      if (kind === 'say' && !decision.say) throw new Error('Le message ne peut pas être vide.');
      if (kind === 'tools') {
        if (!tools.length) throw new Error('Ajoutez au moins un appel.');
        decision.tool_calls = tools.map(tool => {
          if (!tool.robot.trim() || !tool.name.trim()) throw new Error('Indiquez le robot et le nom de chaque appel.');
          const args: unknown = JSON.parse(tool.arguments);
          if (args === null || Array.isArray(args) || typeof args !== 'object') throw new Error('Les arguments doivent être un objet JSON.');
          return { name: tool.name.trim(), target_robot_name: tool.robot.trim(), arguments: args as Record<string, unknown> };
        });
      }
      const command: Command = {
        command_id: attempted.current?.command_id ?? crypto.randomUUID(), session_id: sessionId,
        kind: 'intervention', node_id: detail.id, decision, reason: reason.trim(), expected_decision: expected.trim(),
      };
      if (attempted.current && JSON.stringify(command) !== JSON.stringify(attempted.current)) command.command_id = crypto.randomUUID();
      attempted.current = command;
      setSubmitting(true);
      const result = await sendCommand(runId, command);
      attempted.current = null;
      setMessage(`Intervention ${result.coaching_request_id} acceptée : l’alternative rejoint la réexécution.`);
    } catch (error) {
      if (error instanceof CommandRejected) attempted.current = null;
      setMessage(error instanceof Error ? error.message : String(error));
    }
    finally { setSubmitting(false); }
  }

  return <>
    <section className="section"><h3>Attributs</h3><StructuredValue value={detail.input.attributes} /></section>
    <details className="section"><summary>Outils disponibles</summary><StructuredValue value={detail.input.tools} /></details>
    <section className="section"><h3>Résultat d’exécution</h3><StructuredValue value={detail.execution} /></section>
    {!eligible ? <p className="muted">Une alternative nécessite une décision d’agent dont l’exécution est terminée.</p>
      : !editing ? <button onClick={() => setEditing(true)}>Créer une alternative</button>
      : <form className="coach-form" onSubmit={event => { event.preventDefault(); void submit(); }}>
        <fieldset disabled={submitting}>
          <legend>Nouvelle décision</legend>
          <label>Type<select value={kind} onChange={event => setKind(event.target.value as 'say' | 'tools')}>
            <option value="say">Message (say)</option><option value="tools">Appels d’outils</option>
          </select></label>
          {kind === 'say' ? <label>Message<textarea required value={say} onChange={event => setSay(event.target.value)} /></label>
            : <>{tools.map((tool, index) => <div className="tool-draft" key={index}>
              <label>Robot<input required value={tool.robot} onChange={event => setTools(values => values.map((value, i) => i === index ? { ...value, robot: event.target.value } : value))} /></label>
              <label>Outil<input required value={tool.name} onChange={event => setTools(values => values.map((value, i) => i === index ? { ...value, name: event.target.value } : value))} /></label>
              <label>Arguments JSON<textarea required value={tool.arguments} onChange={event => setTools(values => values.map((value, i) => i === index ? { ...value, arguments: event.target.value } : value))} /></label>
              <button type="button" onClick={() => setTools(values => values.filter((_, i) => i !== index))}>Retirer l’appel</button>
            </div>)}<button type="button" onClick={() => setTools(values => [...values, { robot: '', name: '', arguments: '{}' }])}>Ajouter un appel</button></>}
          <label>Raison du diagnostic<textarea required value={reason} onChange={event => setReason(event.target.value)} /></label>
          <label>Décision attendue<textarea required value={expected} onChange={event => setExpected(event.target.value)} /></label>
          <button type="submit">{submitting ? 'En attente du runner…' : 'Réinjecter la correction'}</button>
        </fieldset>
      </form>}
    {message && <p role="status" className="notice">{message}</p>}
  </>;
}
