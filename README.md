# pdf-cv-editor
Başvurulacak iş ilanına göre CV'nizi yapay zekayla analiz eden ve önerileri, CV'nin tasarımını bozmadan doğrudan CV üzerine işleyen bir web uygulaması.

CV'nizi (PDF, PNG veya JPG) yüklersiniz. Uygulama CV'deki yazıları düzenlenebilir kutulara dönüştürür; arka plan, renkler ve görseller olduğu gibi kalır. İsterseniz ilanın adresini (veya metnini) verirsiniz, Gemini CV'nizi ilana göre okuyup değişiklik önerir. Onayladığınız öneriler CV'ye işlenir ve aynı tasarımda, en fazla 1 MB'lık bir PDF olarak indirilir.

## Özellikler

- **Tasarımı koruyan editör:** Yalnızca yazılar değişir. Kutuları taşıyabilir, boyutlandırabilir, yazı boyutunu/rengini/kalınlığını/hizalamasını değiştirebilir, kopyala-yapıştır yapabilir, yeni metin kutusu ekleyebilir ve geri alabilirsiniz.
- **Resme gömülü yazıları okuma (OCR):** Canva gibi araçlardan çıkan, yazıları resim olarak kaydedilmiş CV'ler de düzenlenebilir.
  - Sütunlar ve yan yana duran rozetler (beceri etiketleri gibi) ayrı kutulara bölünür.
  - Koyu zemin üzerindeki açık renk yazılar ayrıca okunur.
  - Türkçe karakterler desteklenir; emin olunamayan kelimeler İngilizce modelle ikinci kez okunur.
  - Eski yazı silinirken arka plan çevresinden yeniden oluşturulur (inpainting), iz kalmaz.
- **Yapay zekayla OCR düzeltme:** OCR'ın okuduğu metinler, sayfa görüntüsüyle birlikte Gemini'ye gönderilip harf hataları düzeltilir. Düzeltmeler tek tıkla geri alınabilir.
- **İlana göre analiz:**
  - Uyum puanı, kısa değerlendirme ve ilanda olup CV'de geçmeyen anahtar kelimeler gösterilir.
  - Her öneri bir kart olarak gelir. Önerilen metni onaylamadan önce düzenleyebilir, onaylayabilir, reddedebilir veya geri alabilirsiniz.
  - Yapay zekanın CV'de olmayan deneyim veya beceri uydurması yasaktır. İlanın isteyip CV'nizde olmayan şeyler ayrı bir "sende varsa ekle" tavsiyesi olarak gelir.
- **İlan okuma:** Sayfadaki JobPosting verisi (JSON-LD) varsa önce o kullanılır. LinkedIn ilanlarında giriş gerektirmeyen herkese açık sürüm okunur. Okunamazsa ilan metnini yapıştırabilirsiniz.
- **1 MB sınırı:** İndirilen PDF'te yalnızca kullanılan harfler gömülür, gerekirse resimler sıkıştırılır.

## Nasıl çalışır?

| Adım | Kim yapıyor? |
|---|---|
| Metin katmanındaki yazıları çıkarma | PyMuPDF (yerel) |
| Resimdeki yazıların yerini, boyutunu, rengini bulma | Tesseract + OpenCV (yerel) |
| Eski yazıyı silip arka planı tamamlama | OpenCV inpainting (yerel) |
| OCR harf hatalarını düzeltme | Gemini (isteğe bağlı, API anahtarı gerekir) |
| İlana göre analiz ve öneriler | Gemini (API anahtarı gerekir) |
| PDF'i yeniden oluşturma | PyMuPDF (yerel) |

Kutuların konumu ve boyutu tamamen uygulama tarafından belirlenir. Yapay zeka yalnızca metin içeriğiyle çalışır.

## Teknolojiler

- **Backend:** Python 3.12, Flask, Gunicorn
- **PDF işleme:** PyMuPDF
- **OCR:** Tesseract 5 (Türkçe + İngilizce), OpenCV, NumPy, Pillow
- **Yapay zeka:** Google Gemini API (ücretsiz katman), yapılandırılmış JSON çıktısı
- **Frontend:** Tek dosyada sade HTML/CSS/JavaScript (framework yok)
- **Çalıştırma:** Docker, Docker Compose

## Kurulum (Docker ile, önerilen)

Gereksinim: [Docker Desktop](https://www.docker.com/products/docker-desktop/) veya Docker Engine + Compose.

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/<kullanici-adiniz>/<depo-adi>.git
   cd <depo-adi>
   ```
2. [Google AI Studio](https://aistudio.google.com/apikey) adresinden ücretsiz bir Gemini API anahtarı alın.
3. Ortam dosyasını oluşturun ve anahtarınızı yazın:
   ```bash
   cp .env.example .env
   # .env içinde: GEMINI_API_KEY=anahtariniz
   ```
4. Uygulamayı başlatın:
   ```bash
   docker compose up --build -d
   ```
5. Tarayıcıda açın: http://localhost:5000

Faydalı komutlar:

```bash
docker compose logs -f     # logları izle
docker compose down        # durdur
```

> İlk derleme biraz uzun sürebilir: imaj, Tesseract'ın daha isabetli "best" Türkçe/İngilizce modellerini indirir. İndirme başarısız olursa standart modellerle devam edilir.

## Kurulum (Docker olmadan)

Sisteminizde Tesseract (Türkçe ve İngilizce dil paketleriyle) ve Liberation fontları kurulu olmalıdır.

```bash
# Debian / Ubuntu
sudo apt install tesseract-ocr tesseract-ocr-tur tesseract-ocr-eng fonts-liberation

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export GEMINI_API_KEY=anahtariniz  # Windows (PowerShell): $env:GEMINI_API_KEY="anahtariniz"
python app.py
```

Uygulama http://localhost:5000 adresinde açılır.

## Ortam değişkenleri

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `GEMINI_API_KEY` | (boş) | Gemini API anahtarı. Boşsa OCR düzeltme ve ilan analizi çalışmaz; editör ve yerel OCR çalışmaya devam eder. |
| `GEMINI_MODEL` | `gemini-flash-latest` | Kullanılacak model. Model yoğun veya erişilemezse sıradaki yedek modele geçilir. |
| `OCR_LANG` | `tur` | Tesseract dili. |
| `TESSDATA_BEST` | `/opt/tessdata` (Docker) | "Best" Tesseract modellerinin klasörü. Boş bırakılırsa standart modeller kullanılır. |
| `MAX_PDF_BYTES` | `1048576` | İndirilen PDF için üst boyut sınırı (bayt). |
| `DATA_DIR` | `./data` (Docker'da `/data`) | Yüklenen CV'lerin geçici olarak tutulduğu klasör. |
| `PORT` | `5000` | Sunucu portu (`python app.py` ile çalıştırırken). |

## Kullanım

1. Ana sayfada CV'nizi yükleyin.
2. İsterseniz ilan adresini girin veya ilan metnini yapıştırın:
   - **İlana göre analiz et ve düzenle:** Editör açılır ve analiz otomatik başlar.
   - **Analizsiz, direkt editöre geç:** Yalnızca editör açılır. Analizi daha sonra sağ panelden başlatabilirsiniz.
3. Editörde:
   - Tıkla → seç, çift tıkla → yazıyı düzenle, sürükle → taşı, sağ alt köşe → boyutlandır.
   - Klavye kısayolları: `Ctrl+Z` geri al, `Ctrl+C` / `Ctrl+V` kopyala/yapıştır, `Delete` sil, `Enter` düzenle, `Esc` düzenlemeyi bitir.
   - Öneri kartının üzerine gelince ilgili yer CV'de vurgulanır.
4. **PDF indir** ile sonucu indirin.

## API

| Metot | Yol | Açıklama |
|---|---|---|
| `GET` | `/` | Giriş sayfası |
| `GET` | `/editor/<doc_id>` | Editör sayfası |
| `GET` | `/healthz` | Sağlık kontrolü (OCR ve yapay zeka durumu) |
| `POST` | `/api/upload` | CV yükler (`multipart/form-data`, alan adı `cv`), `doc_id` döner |
| `GET` | `/api/doc/<doc_id>` | Sayfa boyutları ve düzenlenebilir bloklar |
| `GET` | `/api/doc/<doc_id>/page/<n>.jpg` | Yazıları silinmiş sayfa arka planı |
| `POST` | `/api/ocr-fix` | OCR bloklarını sayfa görüntüsüne göre Gemini ile düzeltir |
| `POST` | `/api/analyze` | İlana göre analiz ve öneriler (`job_url` veya `job_text`, `blocks`, `doc_id`) |
| `POST` | `/api/export` | Düzenlenmiş blokları PDF'e dönüştürür (en fazla 1 MB) |

## Proje yapısı

```
.
├── app.py               # Flask uygulaması: PDF/OCR işleme, Gemini çağrıları, arayüz (HTML/JS gömülü)
├── requirements.txt     # Python bağımlılıkları
├── Dockerfile           # Tesseract, fontlar ve uygulamayı içeren imaj
├── docker-compose.yml   # Tek komutla çalıştırma
├── .env.example         # Ortam değişkeni şablonu
└── .dockerignore
```

## Gizlilik

- Yüklenen CV'ler yalnızca sunucuda geçici olarak tutulur ve 24 saat sonra otomatik silinir.
- `GEMINI_API_KEY` tanımlıysa CV'nin sayfa görüntüleri ve metni, OCR düzeltmesi ve ilan analizi için Google Gemini API'ye gönderilir. Bunu istemiyorsanız anahtarı tanımlamayın; editör ve yerel OCR çalışmaya devam eder.
- `.env` dosyanızı (API anahtarınızı) depoya **eklemeyin**.

## Bilinen sınırlamalar

- Tüm metin, CV'deki baskın fonta en yakın tek bir yazı ailesiyle (Liberation Sans / Serif) yeniden yazılır. Orijinal fontun birebir aynısı kullanılmaz.
- Bir satır içinde karışık stiller (ör. kalın "E-posta:" + normal metin) tek stile indirgenir.
- OCR'ın yazı boyutu ve kalınlık tahmini sezgiseldir. Gerekirse editörden düzeltilebilir.
- Vektör çizgilerine dönüştürülmüş (outline) yazılar okunmaz.
- Bazı ilan siteleri içeriği JavaScript ile yüklediği veya giriş istediği için okunamayabilir. Bu durumda ilan metnini yapıştırın.
- En fazla 5 sayfalık CV'ler desteklenir.
