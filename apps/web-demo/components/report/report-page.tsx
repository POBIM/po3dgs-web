import { useT } from "../../lib/use-studio";

export function ReportPage() {
  const t = useT();
  return (
    <section className="page" id="page-report">
      <h1 className="page-title">{t("rail.report")}</h1>
    </section>
  );
}
