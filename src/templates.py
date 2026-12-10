"""Ready-made analysis templates: a name, a report title and a question the LLM turns into code."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Template:
    title: str
    title_en: str
    description: str
    question: str


TEMPLATES: dict[str, Template] = {
    "genel-bakis": Template(
        "Genel Bakış", "Overview", "Sayısal ve kategorik sütunların özeti + dağılım grafiği",
        "Veri setine genel bakış yap: her sayısal sütun için ortalama, medyan, min ve max; "
        "her kategorik sütun için en sık 5 değer. En az bir dağılım grafiği çiz."),
    "kategori": Template(
        "Kategori Analizi", "Category Analysis", "Ana kategoriye göre ana metriğin ortalaması ve toplamı",
        "Ana kategorik sütuna göre ana sayısal metriğin ortalamasını ve toplamını hesapla, "
        "büyükten küçüğe sırala ve çubuk grafik çiz."),
    "zaman-serisi": Template(
        "Zaman Serisi", "Time Series", "Ana tarih sütununa göre kayıt sayısı ve ana metrik ortalaması",
        "Ana tarih sütununa göre günlük kayıt sayısını ve ana sayısal metriğin ortalamasını hesapla, "
        "geçersiz tarihleri dışarıda bırak ve kaç tanesinin atıldığını söyle. Çizgi grafik çiz."),
    "iliski": Template(
        "İlişki Analizi", "Correlation Analysis", "Sayısal sütunlar arası korelasyonlar + ısı haritası",
        "Sayısal sütunlar arasındaki korelasyonları hesapla, en güçlü 5 ilişkiyi listele "
        "ve korelasyon ısı haritası çiz."),
    "veri-kalitesi": Template(
        "Veri Kalitesi", "Data Quality", "Eksik, tekrar, geçersiz değer ve tutarsızlık raporu",
        "Veri kalitesi raporu hazırla: eksik değerler, tekrar eden kayıtlar, geçersiz veya aykırı değerler, "
        "tutarsız kategoriler ve bozuk tarihler. Her biri için kaç kayıt etkilendiğini ve nasıl "
        "temizlenebileceğini yaz."),
}


def resolve_question(template: str | None, question: str | None,
                     lang: str = "tr") -> tuple[str, str | None]:
    """Return (question for the LLM, report title). A user question refines the template."""
    if template is None:
        if not question:
            raise ValueError("Give a question or --template (see --list-templates)")
        return question, None
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Available: {', '.join(TEMPLATES)}")
    t = TEMPLATES[template]
    title = t.title_en if lang == "en" else t.title
    return (f"{t.question} Ek odak: {question}" if question else t.question), title


def list_templates() -> str:
    return "\n".join(f"  {name:<14} {t.description}" for name, t in TEMPLATES.items())
