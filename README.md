# 🩺 Self-Healing Data Analyst

Yerel veri dosyalarını (CSV, SQLite, DuckDB) doğal dilde sorulan sorulara göre analiz eden, **hata yaptığında kendi kodunu düzelten** bir [LangGraph](https://langchain-ai.github.io/langgraph/) ajanı.

Bir soru sorarsın. Ajan veriyi profiller (veri kalitesi sorunlarını da bulur), LLM ile analiz kodu yazar ve bu kodu izole bir süreçte çalıştırır. Kod hata verirse ya da **sonuç mantıksızsa** (temizlenmemiş değerler, tekrarlar, NaN) sebebi LLM'e geri gönderir ve düzeltilmiş kodu tekrar dener. Sonunda kısa bir Markdown raporu ve varsa grafikleri üretir.

```text
$ python -m src.cli data/satislar.csv "Aylara göre toplam satış nasıl değişiyor?"
```

---

## ✨ Özellikler

- **Kendini onaran döngü:** Çalışma hatası, zaman aşımı, güvenlik ihlali veya doğrulayıcının reddi olursa sebep bir sonraki denemenin promptuna eklenir. Deneme sayısı sınırlıdır.
- **Sonuç doğrulama:** Kod hatasız çalışsa bile sonuç kontrol edilir. Önce LLM'siz ön kontrol (boş çıktı, `NaN`/`inf`), sonra tek bir LLM çağrısında hem doğrulama hem rapor yazımı yapılır.
- **Veri kalitesi bayrakları:** Profiler tekrar eden satırları (id sütunları hariç olanlar dahil), negatif değerleri, `N/A` gibi sentinel metinleri, metin olarak saklanan sayıları (`124,500`) ve büyük/küçük harf farklarını bulur. LLM bunları temizlemesi için uyarılır.
- **Düşük maliyet:** Düşünme (thinking) kapalı, `max_tokens` sınırlı, prompt önbellek dostu, kullanılan token'lar her çalıştırmada yazdırılır (aşağıda).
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
    E -->|çalıştı| V[validate<br/>sonuç kontrolü + rapor gövdesi]
    E -->|hata, deneme hakkı var| G
    E -->|hata, hak bitti| R[report<br/>report.md]
    V -->|OK| R
    V -->|FIX, deneme hakkı var| G
    V -->|FIX, hak bitti| R
    R --> F([Bitir])
```

| Düğüm | Görevi |
|---|---|
| `profile` | Veriyi okur, profili (veri kalitesi bayraklarıyla) ve LLM'e verilecek yükleme kodunu hazırlar |
| `generate` | Soru, profil ve varsa önceki hata ile LLM'den kod ister |
| `execute` | Kodu güvenlik kontrolünden geçirip izole süreçte çalıştırır |
| `validate` | Önce LLM'siz ön kontrol yapar, sonra tek çağrıda `FIX: <sebep>` veya `OK` + rapor gövdesi alır |
| `report` | `outputs/report.md` dosyasını yazar (LLM çağırmaz). Doğrulanamayan sonuç "UNVERIFIED" uyarısıyla yazılır |

## 🚀 Kurulum

Python 3.10 veya üzeri gerekir.

```bash
git clone https://github.com/tarihte1110/self-healing-data-analyst_agent.git
cd self-healing-data-analyst_agent
pip install -r requirements.txt
```

DeepSeek anahtarını `.env` dosyasına yaz (`.env.example` dosyasını kopyalayabilirsin):

```ini
DEEPSEEK_API_KEY=anahtarini_buraya_yaz
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_THINKING=0
```

`DEEPSEEK_THINKING=1` modelin düşünme modunu açar. Daha yavaş ve pahalıdır, çünkü düşünme token'ları çıktı olarak faturalanır.

> `.env` dosyası `.gitignore` içindedir. Anahtarını asla commit'leme.

## 🖥️ Kullanım

```bash
# CSV
python -m src.cli data/satislar.csv "En çok gelir getiren 5 ürün hangisi?"

# SQLite veya DuckDB, birden fazla tablo varsa --table gerekir
python -m src.cli data/sirket.db "Departmana göre ortalama maaş?" --table calisanlar

# Seçenekler
python -m src.cli data/veri.csv "Soru" --output-dir outputs --max-attempts 5

# Doğrulamayı kapat (daha ucuz, rapor yalnızca çıktıdan yazılır)
python -m src.cli data/veri.csv "Soru" --no-validate
```

| Seçenek | Açıklama | Varsayılan |
|---|---|---|
| `--table` | SQLite/DuckDB tablo adı | tek tablo varsa otomatik |
| `--output-dir` | Rapor ve grafiklerin yazılacağı klasör | `outputs` |
| `--max-attempts` | En fazla kod deneme sayısı (doğrulama reddi de bir deneme sayılır) | `3` |
| `--no-validate` | Sonuç doğrulamasını atlar | kapalı |

**Çıkış kodları:** `0` başarılı, `1` analiz başarısız veya doğrulanamadı, `2` girdi veya anahtar hatası.

Her çalıştırma sonunda kullanım yazdırılır:

```text
tokens: {'calls': 2, 'prompt_tokens': 2744, 'completion_tokens': 1114, 'cache_hit_tokens': 1152}
```

Python içinden de kullanılabilir:

```python
from src.graph import run_analysis
from src.llm import make_deepseek_llm

llm = make_deepseek_llm()
state = run_analysis(llm, "Soru", "data/veri.csv", "outputs", validate=True)
print(state["report"], llm.usage)
```

## 💸 Maliyeti düşük tutma

| Önlem | Etki |
|---|---|
| Düşünme modu kapalı (`thinking: disabled`) | Gerçek bir denemede çıktı token'ı yaklaşık 10 kat düştü (2 çağrıda 10.050 → ~1.100) |
| Doğrulama ve rapor tek çağrıda | Başarılı yolda ek LLM çağrısı yok |
| LLM'siz ön kontrol | Boş çıktı veya `NaN` varsa doğrulama çağrısı yapılmaz |
| Sabit prompt öneki | Kurallar ve profil başta, soru ve geri bildirim sonda: yeniden denemelerde DeepSeek önbelleği devreye girer |
| `max_tokens=400` (doğrulama) | Çıktı uzunluğu sınırlı |
| Sıkıştırılmış profil, 3 örnek satır, kırpılmış kod ve çıktı | Daha kısa girdi |
| Deneme tavanı (`--max-attempts`) | Hatalı döngü sınırsız para harcayamaz |

## 🗂️ Proje yapısı

```text
.
├── data/                 # girdi dosyaların (news.csv: kasıtlı kirli 30 kayıtlık test verisi)
├── outputs/              # rapor ve grafikler
├── src/
│   ├── cli.py            # komut satırı arayüzü
│   ├── graph.py          # LangGraph akışı ve yönlendirme
│   ├── nodes.py          # profile / generate / execute / validate / report düğümleri
│   ├── state.py          # AgentState
│   ├── llm.py            # DeepSeek istemcisi (token sayacı ile)
│   ├── loader.py         # CSV / SQLite / DuckDB okuyucu
│   └── tools/
│       ├── profiler.py   # deterministik veri profili + kalite bayrakları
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
- **Doğrulayıcı da bir LLM'dir.** Kendi hatasını kaçırabilir. Anlamsal örtüşmeleri (ör. farklı dillerde benzer kategoriler) her zaman yakalamaz. Kritik sonuçları elle kontrol et.
- **Veritabanları salt okunur açılır,** ama bu LLM'e verilen bir yönlendirmedir. Üretilen kodun yazmasını engellemez. Önemli veritabanlarının kopyasıyla çalış.
- **Verinin bir kısmı DeepSeek'e gönderilir:** sütun adları, kalite bayrakları (kategori değerleri dahil), ilk 3 örnek satır, üretilen kod ve çıktının son 3000 karakteri. Hassas veriyle kullanma.

## 🛣️ Yol haritası

- [x] Profiler ve güvenli yürütücü
- [x] LangGraph durumu ve kendini onaran döngü
- [x] DeepSeek bağlantısı
- [x] CLI
- [x] SQLite ve DuckDB girdisi
- [x] Markdown rapor düğümü
- [x] Gerçek LLM ile uçtan uca deneme
- [x] Prompt'ta veri temizleme kuralları ve profiler kalite bayrakları
- [x] Sonuç doğrulama düğümü ve maliyet önlemleri
- [ ] Daha fazla gerçek veriyle ve soruyla ölçüm
