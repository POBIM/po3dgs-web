import { resourceMonitor, type ResourceSample } from "@po3dgs/web-sdk";
import { useId, useState, useSyncExternalStore } from "react";
import { useT, type Translate } from "../../lib/use-studio";

const MIB = 1024 ** 2;
const gb = (bytes: number) => (bytes < 100 * MIB ? `${Math.round(bytes / MIB)} MB` : `${+(bytes / MIB / 1024).toFixed(1)} GB`);

interface Meter {
  id: "cpu" | "gpu" | "ram";
  /** From 0 to 1; null when the browser does not tell. */
  share: number | null;
  /** At the end of the bar; the share when left out. */
  value?: string;
  details: string[];
}

/** The meters in the order of the desktop app. */
function metersOf({ cpu, gpu, ram }: ResourceSample, t: Translate): Meter[] {
  const unknown = t("resources.unknown");
  const cores = cpu.cores?.toFixed(1);
  // The reference is coarse: a computer can have more memory than its browser reports.
  const fits = ram.total !== null && ram.bytes <= ram.total;
  return [
    {
      id: "cpu",
      share: cpu.cores !== null && cpu.total ? cpu.cores / cpu.total : null,
      details: [
        !cores ? unknown : cpu.total ? t("resources.cpu", cores, cpu.total) : t("resources.cpu.only", cores),
        ...(cpu.pressure ? [t("resources.machine", t(`resources.pressure.${cpu.pressure}`))] : []),
      ],
    },
    {
      id: "gpu",
      share: gpu.busy,
      details: [
        gpu.busy === null ? unknown : t("resources.gpu", Math.round(gpu.busy * 100)),
        ...(gpu.bytes === null ? [] : [t("resources.gpu.memory", gb(gpu.bytes))]),
      ],
    },
    {
      id: "ram",
      share: fits ? ram.bytes / ram.total! : null,
      value: fits ? undefined : gb(ram.bytes),
      details: [
        ram.total === null ? t("resources.ram.only", gb(ram.bytes)) : t("resources.ram.of", gb(ram.bytes), gb(ram.total)),
        ...ram.parts.map(({ part, bytes }) => `${t(`resources.part.${part}`)} ${gb(bytes)}`),
      ],
    },
  ];
}

/** CPU, GPU and memory at the foot of the navigation rail: what this app uses, not the whole computer. */
export function ResourceMeters() {
  const t = useT();
  const id = useId();
  const [open, setOpen] = useState(false);
  const sample = useSyncExternalStore(
    resourceMonitor.subscribe,
    () => resourceMonitor.latest,
    () => null
  );
  const meters = sample ? metersOf(sample, t) : (["cpu", "gpu", "ram"] as const).map((id): Meter => ({ id, share: null, details: [] }));
  return (
    <section className="resources" aria-label={t("resources.title")}>
      <button
        className="resources-title"
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen(!open)}
      >
        <span>{t("resources.title")}</span>
        <span className="resources-more">{t("resources.details")}</span>
      </button>
      {meters.map((meter) => {
        const { share } = meter;
        const value = meter.value ?? (share === null ? null : `${Math.round(share * 100)}%`);
        return (
          <div key={meter.id} className="resources-row" title={meter.details.join("\n") || undefined}>
            <span className="resources-name">{meter.id.toUpperCase()}</span>
            <span className="resources-bar" aria-hidden="true">
              {share !== null && (
                <span className={`resources-fill resources-${meter.id}`} style={{ transform: `scaleX(${Math.min(1, share)})` }} />
              )}
            </span>
            <span className="resources-value">
              {value ?? (
                <>
                  <span aria-hidden="true">—</span>
                  <span className="resources-spoken">{t(sample ? "resources.unknown" : "resources.waiting")}</span>
                </>
              )}
            </span>
          </div>
        );
      })}
      <div id={id} hidden={!open} className="resources-details">
        <dl>
          {meters.map((meter) => (
            <div key={meter.id}>
              <dt>{meter.id.toUpperCase()}</dt>
              {(meter.details.length > 0 ? meter.details : [t("resources.waiting")]).map((line) => (
                <dd key={line}>{line}</dd>
              ))}
            </div>
          ))}
        </dl>
        <p>{t("resources.note")}</p>
      </div>
    </section>
  );
}
