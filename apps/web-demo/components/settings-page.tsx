import { DEVICE_PROFILES, type DeviceProfileId, type MaskTargets } from "@po3dgs/web-sdk";
import type { I18nKey, Lang } from "../lib/i18n";
import { studio, type SettingsForm } from "../lib/session";
import type { ThemeChoice } from "../lib/theme";
import { useStudio, useT } from "../lib/use-studio";

const PROFILES: DeviceProfileId[] = ["lite", "balanced", "high"];

const FIELDS: Array<{ key: keyof SettingsForm; label: I18nKey; min: number; max: number; step: number }> = [
  { key: "iterations", label: "settings.total_steps", min: 50, max: 200_000, step: 50 },
  { key: "maxSplats", label: "settings.max_splats", min: 2_000, max: 10_000_000, step: 10_000 },
  { key: "maxDim", label: "settings.train_dim", min: 128, max: 3840, step: 64 },
  { key: "videoFps", label: "settings.video_fps", min: 0.1, max: 30, step: 0.1 },
  { key: "videoFrames", label: "settings.video_frames", min: 6, max: 4000, step: 1 },
];

const LEAVE_OUT: Array<keyof MaskTargets> = ["people", "animals", "sky", "vehicles"];
/** Size of the model that finds them, from `npm run build:models`. */
const LEAVE_OUT_MB = 48;

const THEMES: ThemeChoice[] = ["system", "light", "dark"];
const LANGS: Array<[Lang, string]> = [
  ["en", "English"],
  ["th", "ภาษาไทย"],
];

export function SettingsPage() {
  const t = useT();
  const profile = useStudio((s) => s.profile);
  const recommended = useStudio((s) => s.recommended);
  const settings = useStudio((s) => s.settings);
  const hasInput = useStudio((s) => s.staged !== null);

  return (
    <section className="page">
      <div className="page-header">
        <div className="eyebrow">{t("settings.eyebrow")}</div>
        <h1 className="page-title">{t("settings.title")}</h1>
        <p className="page-subtitle">{t("settings.subtitle")}</p>
      </div>

      <div className="profile-grid">
        {PROFILES.map((id) => {
          const p = DEVICE_PROFILES[id];
          return (
            <button
              key={id}
              className={`card profile-card${profile === id ? " active" : ""}`}
              type="button"
              onClick={() => studio.setProfile(id)}
            >
              <div className="profile-head">
                <span className="profile-name">{t(`quality.${id}`)}</span>
                {recommended === id && <span className="pill pill-teal rec-badge">{t("quality.recommended")}</span>}
              </div>
              <p className="small muted">{t(`quality.${id}.hint`)}</p>
              <div className="profile-specs">
                <div>{t("quality.steps", p.trainConfig.iterations.toLocaleString())}</div>
                <div className="muted small">{t("quality.splats_cap", p.trainConfig.max_splats.toLocaleString())}</div>
                <div className="faint small">{t("quality.dim_frames", p.trainMaxDim, p.videoFrames)}</div>
              </div>
            </button>
          );
        })}
      </div>

      <div className="card">
        <div className="card-title-row">
          <h2 className="section-title">{t("settings.train_card")}</h2>
          <button className="btn-subtle btn-sm" type="button" onClick={studio.resetProfile}>
            {t("settings.reset_profile")}
          </button>
        </div>
        <div className="form-grid">
          {FIELDS.map(({ key, label, min, max, step }) => (
            <label key={key} className="form-field">
              <span className="form-label">{t(label)}</span>
              <input
                type="number"
                min={min}
                max={max}
                step={step}
                value={settings[key]}
                onChange={(e) => studio.editSetting(key, e.target.value)}
              />
            </label>
          ))}
        </div>
      </div>

      <LeaveOut />

      <div className="two-col-cards">
        <Appearance />
        <GpuCard />
      </div>

      <div className="page-footer">
        <button className="btn-subtle" type="button" onClick={() => studio.navigate("import")}>
          {t("common.back")}
        </button>
        <div className="page-footer-right">
          {hasInput ? (
            <button className="btn-primary" type="button" onClick={studio.build}>
              {t("settings.start")}
            </button>
          ) : (
            <span className="small muted">{t("settings.no_input_note")}</span>
          )}
        </div>
      </div>
    </section>
  );
}

function LeaveOut() {
  const t = useT();
  const leaveOut = useStudio((s) => s.leaveOut);
  // A COLMAP project comes with its cameras, and with the masks it had.
  const colmap = useStudio((s) => s.staged?.kind === "colmap");
  if (colmap) return null;
  return (
    <div className="card leave-out">
      <h2 className="section-title">{t("leave_out.title")}</h2>
      <p className="small muted">{t("leave_out.hint", LEAVE_OUT_MB)}</p>
      <div className="leave-out-choices">
        {LEAVE_OUT.map((target) => (
          <label key={target}>
            <input type="checkbox" checked={leaveOut[target] === true} onChange={() => studio.toggleLeaveOut(target)} />
            {t(`leave_out.${target}`)}
          </label>
        ))}
      </div>
      {leaveOut.vehicles && <p className="small muted">{t("leave_out.parked")}</p>}
    </div>
  );
}

function Appearance() {
  const t = useT();
  const theme = useStudio((s) => s.theme);
  const lang = useStudio((s) => s.lang);
  return (
    <div className="card">
      <h2 className="section-title">{t("settings.appearance")}</h2>
      <div className="setting-row">
        <span className="muted">{t("settings.theme_label")}</span>
        <div className="segmented" role="group">
          {THEMES.map((choice) => (
            <button
              key={choice}
              className={`seg-btn${theme === choice ? " active" : ""}`}
              type="button"
              onClick={() => studio.setTheme(choice)}
            >
              {t(`theme.choice.${choice}`)}
            </button>
          ))}
        </div>
      </div>
      <div className="setting-row">
        <span className="muted">{t("settings.lang_label")}</span>
        <div className="segmented" role="group">
          {LANGS.map(([id, name]) => (
            <button
              key={id}
              className={`seg-btn${lang === id ? " active" : ""}`}
              type="button"
              onClick={() => studio.setLang(id)}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

function GpuCard() {
  const t = useT();
  const adapter = useStudio((s) => s.adapter);
  const error = useStudio((s) => s.gpuError);
  const recommended = useStudio((s) => s.recommended);
  const smokeRunning = useStudio((s) => s.smokeRunning);
  return (
    <div className="card">
      <div className="card-title-row">
        <h2 className="section-title">{t("settings.gpu_card")}</h2>
        <button className="btn-subtle btn-sm" type="button" disabled={smokeRunning} onClick={studio.smokeTest}>
          {t(smokeRunning ? "gpu.smoke.running" : "gpu.smoke")}
        </button>
      </div>
      <dl className="kv-grid">
        <dt>{t("settings.gpu_adapter")}</dt>
        <dd>{adapter ? adapter.name || adapter.device_type : (error ?? "—")}</dd>
        <dt>{t("settings.gpu_backend")}</dt>
        <dd>{adapter ? `${adapter.backend} (${adapter.device_type})` : "—"}</dd>
        <dt>{t("settings.gpu_buffer")}</dt>
        <dd>{adapter ? `${Math.round(adapter.max_buffer_size / 1024 ** 2)} MiB` : "—"}</dd>
        <dt>{t("settings.gpu_profile")}</dt>
        <dd>{adapter ? t(`quality.${recommended}`) : "—"}</dd>
      </dl>
    </div>
  );
}
