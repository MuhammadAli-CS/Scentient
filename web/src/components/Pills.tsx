export function Pills({ label, options, onPick }: { label: string; options: string[]; onPick: (v: string) => void }) {
  return (
    <div className="pills" role="group" aria-label={label}>
      <span className="pills-label">{label}</span>
      {options.map((o) => (
        <button key={o} type="button" className="pill" onClick={() => onPick(o)}>
          {o}
        </button>
      ))}
    </div>
  );
}
