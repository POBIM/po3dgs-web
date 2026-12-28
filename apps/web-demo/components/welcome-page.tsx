import type { I18nKey } from "../lib/i18n";
import { studio } from "../lib/session";
import { useStudio, useT } from "../lib/use-studio";

const REPOSITORY = "https://github.com/POBIM/po3dgs-web";

/** Written by scripts/build-licenses.mjs. */
const ALL_LICENSES = "licenses/third-party.txt";

/** Size of the files that `npm run build:models` writes. */
const MODELS_MB = 253;

const STEPS = ["add", "place", "train"] as const;
const RIGHTS = ["use", "sell", "change", "share"] as const;

/** The larger parts made by others. The licence file lists every one. */
const PARTS: ReadonlyArray<{ name: string; url: string; does: I18nKey; license: string }> = [
  {
    name: "LoMa, DaD, DeDoDe",
    url: "https://github.com/davnords/LoMa",
    does: "welcome.part.loma",
    license: "MIT",
  },
  {
    name: "LightGlue",
    url: "https://github.com/cvg/LightGlue",
    does: "welcome.part.lightglue",
    license: "Apache-2.0",
  },
  {
    name: "EoMT",
    url: "https://github.com/tue-mps/eomt",
    does: "welcome.part.eomt",
    license: "MIT",
  },
  {
    name: "Depth Anything 3",
    url: "https://github.com/ByteDance-Seed/Depth-Anything-3",
    does: "welcome.part.da3",
    license: "Apache-2.0",
  },
  {
    name: "DINOv2",
    url: "https://github.com/facebookresearch/dinov2",
    does: "welcome.part.dinov2",
    license: "Apache-2.0",
  },
  {
    name: "Brush",
    url: "https://github.com/ArthurBrussee/brush",
    does: "welcome.part.brush",
    license: "Apache-2.0",
  },
  {
    name: "Burn, CubeCL, wgpu",
    url: "https://github.com/tracel-ai/burn",
    does: "welcome.part.burn",
    license: "MIT / Apache-2.0",
  },
  {
    name: "ONNX Runtime Web",
    url: "https://github.com/microsoft/onnxruntime",
    does: "welcome.part.onnx",
    license: "MIT",
  },
  {
    name: "lambda-twist",
    url: "https://crates.io/crates/lambda-twist",
    does: "welcome.part.twist",
    license: "MPL-2.0",
  },
  {
    name: "Next.js, React",
    url: "https://github.com/vercel/next.js",
    does: "welcome.part.next",
    license: "MIT",
  },
  {
    name: "Sarabun",
    url: "https://github.com/cadsondemak/Sarabun",
    does: "welcome.part.font",
    license: "OFL-1.1",
  },
];

export function WelcomePage() {
  const t = useT();
  const busy = useStudio((s) => s.busy);
  return (
    <section className="page" id="page-welcome">
      <div className="page-header">
        <div className="eyebrow">{t("welcome.eyebrow")}</div>
        <h1 className="page-title welcome-title">{t("welcome.title")}</h1>
        <p className="page-subtitle welcome-subtitle">{t("welcome.subtitle")}</p>
      </div>

      <div className="action-bar">
        <button className="btn-primary" type="button" onClick={() => studio.navigate("import")}>
          {t("welcome.start")}
        </button>
        <button className="btn-subtle" type="button" disabled={busy !== null} onClick={studio.buildSynthetic}>
          {t("welcome.demo")}
        </button>
      </div>

      <ol className="welcome-steps">
        {STEPS.map((step, i) => (
          <li key={step} className="card">
            <span className="rail-mark" aria-hidden="true">
              {i + 1}
            </span>
            <div>
              <h2 className="section-title">{t(`welcome.step.${step}`)}</h2>
              <p className="muted">{t(`welcome.step.${step}.text`)}</p>
            </div>
          </li>
        ))}
      </ol>
      <p className="muted welcome-needs">{t("welcome.needs", MODELS_MB)}</p>

      <div className="card license-card">
        <h2 className="license-headline">{t("license.title")}</h2>
        <p>{t("license.text")}</p>
        <ul className="license-rights">
          {RIGHTS.map((right) => (
            <li key={right}>
              <span className="status-mark done" aria-hidden="true" />
              {t(`license.can.${right}`)}
            </li>
          ))}
        </ul>
        <p>{t("license.yours")}</p>
        <p className="small muted">{t("license.keep")}</p>
        <div className="action-bar">
          <a className="btn-subtle" href={REPOSITORY} target="_blank" rel="noreferrer">
            {t("license.source")}
          </a>
          <a className="btn-subtle" href={`${REPOSITORY}/blob/main/docs/LICENSING.md`} target="_blank" rel="noreferrer">
            {t("license.details")}
          </a>
        </div>
      </div>

      <div className="card parts-card">
        <h2 className="section-title">{t("parts.title")}</h2>
        <p className="muted">{t("parts.text")}</p>
        <table className="parts-table">
          <thead>
            <tr>
              <th scope="col">{t("parts.name")}</th>
              <th scope="col">{t("parts.does")}</th>
              <th scope="col">{t("parts.license")}</th>
            </tr>
          </thead>
          <tbody>
            {PARTS.map((part) => (
              <tr key={part.name}>
                <th scope="row">
                  <a href={part.url} target="_blank" rel="noreferrer">
                    {part.name}
                  </a>
                </th>
                <td>{t(part.does)}</td>
                <td className="parts-license">{part.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="parts-note">
          <h3>{t("parts.loma.title")}</h3>
          <p>{t("parts.loma.text")}</p>
        </div>
        <div className="parts-note">
          <h3>{t("parts.eomt.title")}</h3>
          <p>{t("parts.eomt.text")}</p>
        </div>
        <div className="parts-note">
          <h3>{t("parts.da3.title")}</h3>
          <p>{t("parts.da3.text")}</p>
        </div>
        <p className="small muted">{t("parts.summary")}</p>
        <div className="action-bar">
          <a className="btn-subtle" href={ALL_LICENSES} target="_blank" rel="noreferrer">
            {t("parts.all")}
          </a>
        </div>
      </div>
    </section>
  );
}
