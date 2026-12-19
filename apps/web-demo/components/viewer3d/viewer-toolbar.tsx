import type { ViewerPreset, ViewerTool } from "@po3dgs/web-sdk";
import { useId, useRef, useSyncExternalStore, type MouseEvent, type ReactNode } from "react";
import type { I18nKey } from "../../lib/i18n";
import { jobLog } from "../../lib/job-log";
import { studio, type Backdrop } from "../../lib/session";
import { useStudio, useT } from "../../lib/use-studio";
import { sharedViewer, useSharedViewer } from "./shared-viewer";

const TOOLS: ViewerTool[] = ["orbit", "pick", "fly"];
const PRESETS: Array<[ViewerPreset, I18nKey]> = [
  ["iso", "viewer.iso"],
  ["front", "viewer.front"],
  ["top", "viewer.top"],
  ["right", "viewer.side"],
];
const BACKDROPS: Array<[Backdrop, I18nKey]> = [
  ["studio", "bg.studio"],
  ["daylight", "bg.daylight"],
  ["paper", "bg.paper"],
];

/** Whether the job has something changes twice in a job, not with every copy of it. */
function useJobHas(has: () => boolean): boolean {
  return useSyncExternalStore(jobLog.subscribe, has, () => false);
}
const splatsThere = () => jobLog.splats !== null;
const camerasThere = () => (jobLog.map?.photos.length ?? 0) > 0;

/** After a click the keys should act on the picture; who came by keyboard stays on the button. */
const focusPicture = (e: MouseEvent) => {
  if (e.detail > 0) sharedViewer.focus();
};

export function ViewerToolbar() {
  const t = useT();
  const { options } = useSharedViewer();
  const hasSplats = useJobHas(splatsThere);
  const hasCameras = useJobHas(camerasThere);
  const backdrop = useStudio((s) => s.backdrop);
  const layer = hasSplats ? options.layer : "points";

  return (
    <div className="ribbon-bar viewer-toolbar" role="toolbar" aria-label={t("viewer.canvas")}>
      <div className="ribbon-group" role="group" aria-label={t("viewer.tools")}>
        {TOOLS.map((tool) => (
          <Choice
            key={tool}
            on={options.tool === tool}
            title={t(`viewer.${tool}.hint`)}
            onClick={(e) => {
              sharedViewer.setOptions({ tool });
              focusPicture(e);
            }}
          >
            {t(`viewer.${tool}`)}
          </Choice>
        ))}
      </div>

      <div className="ribbon-group">
        <button
          className="ribbon-btn"
          type="button"
          title={t("viewer.reset.hint")}
          onClick={(e) => {
            sharedViewer.reset();
            focusPicture(e);
          }}
        >
          {t("viewer.reset")}
        </button>
        <Menu label={t("viewer.view_menu")}>
          <div className="viewer-menu-row">
            {PRESETS.map(([preset, key]) => (
              <button key={preset} className="ribbon-btn" type="button" onClick={() => sharedViewer.look(preset)}>
                {t(key)}
              </button>
            ))}
            <button
              className="ribbon-btn"
              type="button"
              disabled={!hasCameras}
              title={t("viewer.from_camera.hint")}
              onClick={(e) => {
                // The panel would lie over the photo.
                e.currentTarget.closest<HTMLElement>("[popover]")?.hidePopover();
                sharedViewer.lookThroughFirst();
                sharedViewer.focus();
              }}
            >
              {t("viewer.from_camera")}
            </button>
          </div>
          <Slider
            label={t("viewer.fly_speed")}
            hint={t("viewer.fly_speed.hint")}
            value={options.flySpeed}
            min={0.1}
            max={10}
            logarithmic
            onChange={(flySpeed) => sharedViewer.setOptions({ flySpeed })}
          />
          <Check label={t("viewer.rotate")} on={options.autoRotate} onChange={(autoRotate) => sharedViewer.setOptions({ autoRotate })} />
        </Menu>
        <span className="ribbon-sep" aria-hidden="true" />
        <span className="viewer-layers" role="group" aria-label={t("viewer.layers")}>
          <Choice on={layer === "points"} onClick={() => sharedViewer.setOptions({ layer: "points" })}>
            {t("viewer.points")}
          </Choice>
          <Choice
            on={layer === "splats"}
            disabled={!hasSplats}
            title={hasSplats ? undefined : t("viewer.splats.none")}
            onClick={() => sharedViewer.setOptions({ layer: "splats" })}
          >
            {t("viewer.splats")}
          </Choice>
        </span>
        <Menu label={t("viewer.display_menu")}>
          <Slider
            label={t("viewer.splat_size")}
            value={options.splatScale}
            min={0.1}
            max={1.5}
            onChange={(splatScale) => sharedViewer.setOptions({ splatScale })}
          />
          <Check label={t("viewer.cameras")} on={options.showCameras} onChange={(on) => sharedViewer.showCameras(on)} />
          <Slider
            label={t("viewer.camera_size")}
            value={options.cameraScale}
            min={0.02}
            max={5}
            logarithmic
            onChange={(cameraScale) => sharedViewer.setOptions({ cameraScale })}
          />
          <Check label={t("viewer.horizon")} on={options.showHorizon} onChange={(showHorizon) => sharedViewer.setOptions({ showHorizon })} />
          <div className="viewer-menu-row" role="group" aria-label={t("viewer.backdrop")}>
            <span className="viewer-menu-label">{t("viewer.backdrop")}</span>
            {BACKDROPS.map(([kind, key]) => (
              <Choice key={kind} on={backdrop === kind} onClick={() => studio.setBackdrop(kind)}>
                {t(key)}
              </Choice>
            ))}
          </div>
        </Menu>
      </div>
    </div>
  );
}

interface ChoiceProps {
  on: boolean;
  title?: string;
  disabled?: boolean;
  onClick: (e: MouseEvent) => void;
  children: ReactNode;
}

function Choice({ on, children, ...button }: ChoiceProps) {
  return (
    <button className={`ribbon-btn${on ? " active" : ""}`} type="button" aria-pressed={on} {...button}>
      {children}
    </button>
  );
}

/**
 * A button that opens a panel. The browser closes it with Escape or a click elsewhere and draws it
 * above everything, so the rounded frames around the view do not cut it off.
 */
function Menu({ label, children }: { label: string; children: ReactNode }) {
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);

  /** Below the button, inside the window. */
  const place = () => {
    const at = button.current!.getBoundingClientRect();
    const { style, offsetWidth } = panel.current!;
    style.top = `${at.bottom + 6}px`;
    style.left = `${Math.max(8, Math.min(at.left, document.documentElement.clientWidth - offsetWidth - 8))}px`;
  };

  return (
    <>
      <button ref={button} className="ribbon-btn viewer-menu-button" type="button" popoverTarget={id}>
        {label}
      </button>
      <div
        ref={panel}
        id={id}
        className="viewer-menu"
        popover="auto"
        role="group"
        aria-label={label}
        onToggle={(e) => {
          if (e.newState !== "open") return;
          place();
          // The page moves away under an open panel.
          window.addEventListener("scroll", () => panel.current?.hidePopover(), { once: true, capture: true });
        }}
      >
        {children}
      </div>
    </>
  );
}

function Check({ label, on, onChange }: { label: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <label className="viewer-menu-check">
      <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

interface SliderProps {
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  /** Equal steps multiply the value, for a range of sizes. */
  logarithmic?: boolean;
  onChange: (value: number) => void;
}

function Slider({ label, hint, value, min, max, logarithmic = false, onChange }: SliderProps) {
  const to = logarithmic ? Math.log : Number;
  const from = logarithmic ? Math.exp : Number;
  const shown = `${value.toFixed(2)}×`;
  return (
    <label className="viewer-menu-slider" title={hint}>
      <span className="viewer-menu-label">{label}</span>
      <input
        type="range"
        min={to(min)}
        max={to(max)}
        step="any"
        value={to(value)}
        aria-valuetext={shown}
        onChange={(e) => onChange(from(Number(e.target.value)))}
      />
      <output>{shown}</output>
    </label>
  );
}
