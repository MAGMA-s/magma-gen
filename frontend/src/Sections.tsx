import type { ReactNode } from 'react';

export function StructuredValue({ value }: { value: unknown }) {
  if (value === null) return <span className="muted">null</span>;
  if (value === undefined) return <span className="muted">—</span>;
  if (Array.isArray(value)) {
    if (!value.length) return <span>[]</span>;
    const first = value[0];
    const columns = first && typeof first === 'object' && !Array.isArray(first) ? Object.keys(first) : [];
    const table = columns.length > 0 && value.every(row => row && typeof row === 'object' && !Array.isArray(row)
      && Object.keys(row).length === columns.length && columns.every(key => key in row && (row[key] === null || typeof row[key] !== 'object')));
    return <div>{table
      ? <div style={{ overflowX: 'auto' }}><table><thead><tr>{columns.map(key => <th key={key}>{key}</th>)}</tr></thead><tbody>{value.map((row, index) => <tr key={index}>{columns.map(key => <td key={key}><StructuredValue value={row[key]} /></td>)}</tr>)}</tbody></table></div>
      : <ol start={0} className="value-list">{value.map((item, index) => <li key={index}><StructuredValue value={item} /></li>)}</ol>}</div>;
  }
  if (typeof value === 'object') {
    if ('type' in value && 'content' in value && typeof value.type === 'string') {
      return <div className="text-value"><strong>{value.type} : </strong><StructuredValue value={value.content} /></div>;
    }
    const entries = Object.entries(value);
    if (!entries.length) return <span>{'{}'}</span>;
    return <dl className="properties">{entries.map(([key, item]) => <div key={key}><dt>{key} :</dt><dd><StructuredValue value={item} /></dd></div>)}</dl>;
  }
  return <span className="text-value" style={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{String(value)}</span>;
}

export function Section({ title, value, open = false, children }: { title: string; value?: unknown; open?: boolean; children?: ReactNode }) {
  return <details className="section" open={open}><summary>{title}</summary><div className="section-content">{children ?? <StructuredValue value={value} />}</div></details>;
}

export function Notice({ children }: { children: ReactNode }) { return <p className="notice">{children}</p>; }
