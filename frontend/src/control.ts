export interface Decision {
  say: string;
  tool_calls: Array<{ name: string; target_robot_name: string; arguments: Record<string, unknown> }>;
}

export interface Command {
  command_id: string;
  session_id: string;
  kind: 'coach_mode' | 'intervention';
  enabled?: boolean;
  node_id?: number;
  decision?: Decision;
  reason?: string;
  expected_decision?: string;
}

export interface CommandResult {
  command_id: string;
  status: 'pending' | 'accepted' | 'rejected';
  message?: string;
  coaching_request_id?: number;
}

export interface InterventionSubmission {
  command: Command;
  status: 'sending' | 'accepted' | 'failed';
  message?: string;
  retryCommandId?: string;
}

export class CommandRejected extends Error {}

export async function sendCommand(runId: string, command: Command, signal?: AbortSignal): Promise<CommandResult> {
  const url = `/api/runs/${encodeURIComponent(runId)}/commands`;
  const response = await fetch(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(command), signal,
  });
  const value = await response.json();
  if (!response.ok) throw new CommandRejected(typeof value.detail === 'string' ? value.detail : 'Commande invalide');
  let result: CommandResult = value;
  const deadline = Date.now() + 30000;
  while (result.status === 'pending') {
    if (Date.now() >= deadline) throw new Error('Confirmation du runner non reçue. Réessayez avec la même commande.');
    await new Promise(resolve => setTimeout(resolve, 500));
    signal?.throwIfAborted();
    const confirmation = await fetch(`${url}/${encodeURIComponent(command.command_id)}`, { signal });
    const content = await confirmation.json();
    if (!confirmation.ok) throw new Error(content.detail ?? 'Confirmation inaccessible');
    result = content;
  }
  if (result.status === 'rejected') throw new CommandRejected(result.message ?? 'Intervention refusée');
  return result;
}
