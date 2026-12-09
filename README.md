# 🩺 Self-Healing Data Analyst

Yerel veri dosyalarını (CSV, SQLite, DuckDB) doğal dilde sorulan sorulara göre analiz eden, **hata yaptığında kendi kodunu düzelten** bir [LangGraph](https://langchain-ai.github.io/langgraph/) ajanı.

Bir soru sorarsın. Ajan veriyi profiller, LLM ile analiz kodu yazar ve bu kodu izole bir süreçte çalıştırır. Kod hata verirse hatayı LLM'e geri gönderir, düzeltilmiş kodu tekrar dener. Sonunda kısa bir Markdown raporu ve varsa grafikleri üretir.

```text
$ python -m src.cli data/satislar.csv "Aylara göre toplam satış nasıl değişiyor?"
```

---

## ✨ Özellikler

- **Kendini onaran döngü:** Çalışma hatası, zaman aşımı veya güvenlik ihlali olursa hata metni bir sonraki denemenin promptuna eklenir. Deneme sayısı sınırlıdır.
- **Yerel girdi:** CSV, SQLite (`.sqlite`, `.sqlite3`, `.db`) ve DuckDB (`.duckdb`). Ücretli arama veya veri API'si yok.
- **Deterministik profilleme:** Sütun tipleri, eksik değerler, sayısal özet ve örnek satırlar her çalıştırmada aynı çıkar.
- **Güvenli yürütme:** Üretilen kod önce AST ile taranır, sonra ayrı bir Python sürecinde zaman aşımıyla çalışır.
- **Grafik tespiti:** Çalıştırma sırasında oluşan veya güncellenen `.png` dosyaları otomatik bulunur ve rapora eklenir.
- **Sağlayıcıdan bağımsız LLM:** LLM, `str -> str` tipinde sade bir fonksiyondur. Varsayılan sağlayıcı DeepSeek'tir, istenirse başka biri takılabilir.

## 🧭 Nasıl çalışır

```mermaid
flowchart LR
    S([Başla]) --> P[profile<br/>veriyi profille]
    P --> G[generate<br/>LLM kod yazar]
    G --> E[execute<br/>AST kontrolü + subprocess]
    E -->|başarılı| R[report<br/>report.md]
    E -->|hata, deneme hakkı var| G
    E -->|hata, hak bitti| R
    R --> F([Bitir])
```

| Düğüm | Görevi |
|---|---|
| `profile` | Veriyi okur, profili ve LLM'e verilecek yükleme kodunu hazırlar |
| `generate` | Soru, profil ve varsa önceki hata ile LLM'den kod ister |
| `execute` | Kodu güvenlik kontrolünden geçirip izole süreçte çalıştırır |
| `report` | Sonucu `outputs/report.md` dosyasına yazar |

## 🚀 Kurulum

Python 3.10 veya üzeri gerekir.

```bash
git clone https://github.com/KULLANICI_ADIN/REPO_ADI.git
cd REPO_ADI
pip install -r requirements.txt
```

DeepSeek anahtarını `.env` dosyasına yaz (`.env.example` dosyasını kopyalayabilirsin):

```ini
DEEPSEEK_API_KEY=anahtarini_buraya_yaz
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

> `.env` dosyası `.gitignore` içindedir. Anahtarını asla commit'leme.

## 🖥️ Kullanım

```bash
# CSV
python -m src.cli data/satislar.csv "En çok gelir getiren 5 ürün hangisi?"

# SQLite veya DuckDB, birden fazla tablo varsa --table gerekir
python -m src.cli data/sirket.db "Departmana göre ortalama maaş?" --table calisanlar

# Seçenekler
python -m src.cli data/veri.csv "Soru" --output-dir outputs --max-attempts 5
```

| Seçenek | Açıklama | Varsayılan |
|---|---|---|
| `--table` | SQLite/DuckDB tablo adı | tek tablo varsa otomatik |
| `--output-dir` | Rapor ve grafiklerin yazılacağı klasör | `outputs` |
| `--max-attempts` | En fazla kod deneme sayısı | `3` |

**Çıkış kodları:** `0` başarılı, `1` analiz başarısız, `2` girdi veya anahtar hatası.

Python içinden de kullanılabilir:

```python
from src.graph import run_analysis
from src.llm import make_deepseek_llm

state = run_analysis(make_deepseek_llm(), "Soru", "data/veri.csv", "outputs")
print(state["report"])
```

## 🗂️ Proje yapısı

```text
.
├── data/                 # girdi dosyaların
├── outputs/              # rapor ve grafikler
├── src/
│   ├── cli.py            # komut satırı arayüzü
│   ├── graph.py          # LangGraph akışı ve yönlendirme
│   ├── nodes.py          # profile / generate / execute / report düğümleri
│   ├── state.py          # AgentState
│   ├── llm.py            # DeepSeek istemcisi
│   ├── loader.py         # CSV / SQLite / DuckDB okuyucu
│   └── tools/
│       ├── profiler.py   # deterministik veri profili
│       └── executor.py   # AST kontrolü, subprocess, timeout, .png tespiti
└── tests/                # pytest testleri (aşama aşama)
```

## 🧪 Test

```bash
python -m pytest -q
```

Testler gerçek LLM çağırmaz. Sahte (fake) bir LLM ile döngünün mantığını, yürütücüyü, yükleyicileri ve CLI'yi doğrular.

## 🔒 Güvenlik ve gizlilik

- **Kod yürütme gerçek bir sandbox değildir.** AST kontrolü `os`, `sys`, `subprocess`, `socket` gibi modülleri, `eval`, `exec`, `open` çağrılarını ve `__dunder__` erişimini engeller. Ancak bellek, CPU ve dosya sistemi sınırı yoktur. Güvenilmeyen kodu çalıştırıyorsan container kullan.
- **Veritabanları salt okunur açılır,** ama bu LLM'e verilen bir yönlendirmedir. Üretilen kodun yazmasını engellemez. Önemli veritabanlarının kopyasıyla çalış.
- **Verinin bir kısmı DeepSeek'e gönderilir:** sütun adları, ilk 5 örnek satır ve kod çıktısının son 4000 karakteri. Hassas veri için `sample_rows` değerini düşür.

## 🛣️ Yol haritası

- [x] Profiler ve güvenli yürütücü
- [x] LangGraph durumu ve kendini onaran döngü
- [x] DeepSeek bağlantısı
- [x] CLI
- [x] SQLite ve DuckDB girdisi
- [x] Markdown rapor düğümü
- [ ] Gerçek LLM ile uçtan uca deneme ve prompt ayarı
