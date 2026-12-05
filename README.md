# airews: Hava sahası radar tehlike erken uyarı sistemi

Görüntü İşleme dersi projesi. Sentetik radar verisinden hava sahası tehlikelerini (korunan bölgeye drone girişi, drone ile insanlı hava aracı arasında güvenli mesafe kaybı) olay gerçekleşmeden önce tahmin eder ve kademeli uyarı üretir. Drone/kuş sınıflandırıcısı gerçek KTH 77 GHz radar kayıtlarıyla eğitilir ve test edilir. Sonuçlar yerel bir web arayüzünde canlı gösterilir.

Tüm sonuçlar simülasyonla doğrulanmış yöntemdir. Saha performansı iddia edilmez. Proje yalnızca sivil hava sahası koruması için tespit ve erken uyarı yapar.

## Dürüstlük notu: ne gerçek, ne simülasyon

| Parça | Durum | Kanıt |
|---|---|---|
| KTH 77 GHz gerçek radar kayıtlarında drone/kuş sınıflandırıcı | **Gerçek veri, çevrimdışı.** Çalışma anında demoda kullanılmaz. | validation makro-F1 0,9343 (kayıt bazlı bölünme), `docs/reports/kth-step1k-classifier.md` |
| Demodaki "Radar Simülasyonu" sekmesi | **Simülasyon.** Sahne sentetiktir, radar donanımı yoktur; ekranda her zaman "SİMÜLASYON" şeridi vardır. Ama hedefler artık bir senaryo listesinden değil, **projenin kendi zincirinden** gelir: render → CA-CFAR → morfoloji → bileşen etiketleme → GNN+EKF izleyici. Radar merkezde, tam 360°, her **0,2 s**'de bir tam kare (5 Hz). Ekrandaki dönen tarama çizgisi veri hızından **ayrıdır**: saniyede bir tur atar ve yalnızca kozmetiktir; blipler kareler arasında ilerlemez. Görüntü varsayılan olarak **200 m**'ye yakınlaştırılmıştır (60 m'lik korunan bölge okunabilsin diye), ama zincir her zaman 1000 m'ye kadar ölçer — görüş dışı hedefler tabloda kalır ve sayılır. Gerçek radar verisi gelince yalnızca `stream/radar_source.py` arayüzünün bir uygulaması değişir (`make_radar_source()`). | `src/airews/eval/radar_live_source.py`, ADR-010 ek maddesi 2026-12-05 |
| Radar sekmesindeki alarm | **Ölçülmüş eşik, uydurma değil.** Çalışma noktası `experiments/E1-radar-5hz-fine/` koşusundan, koşudan *önce* yazılmış bir seçim kuralıyla donduruldu ve `configs/radar/demo_operating_point.json` dosyasında durur; ölçülen yanlış alarm/saat ekranda alarm kutusunun altında yazar. Dosya yoksa — ya da farklı bir tarama hızında/geometride dondurulmuşsa — sunucu alarmlı modu **başlatmaz**. Ölçülen: 2,283 saat iyi niyetli trafikte **0 yanlış alarm**, H1 recall 0,714 [0,603, 0,825], medyan öncelik **10,7 s**. **SC2'nin oran ayağı karşılanıyor, öncelik ayağı karşılanmıyor** (20 s öncelikte recall 0,016) ve dondurulan dosya bunu iki ayrı alanda söyler. "0 yanlış alarm" sıfır olaydan gelen bir nokta tahminidir: tek yanlı %95 üst sınırı ~1,3/saat, yani ölçüm 1,0 sınırının biraz üstünü **dışlayamaz**. | `experiments/E1-radar-5hz-fine/PREREGISTRATION.md`, `RESULTS.md` |
| Radar sekmesindeki sınıf | **Yok.** Track P zinciri G2'ye kadar sınıf-bağımsızdır: her hedef "bilinmeyen" ve **alarmı bir kuş da yükseltebilir** (E1'de ölçülmüş H3 rahatsızlık sorunu). Mikro-Doppler simülatörü + KTH sınıflandırıcısı Aşama 2'dir ve kurulmadı. | `docs/SCOPE-FENCE.md`, ADR-010 ek maddesi |
| Kamera sekmesindeki kalibrasyon paneli | **İşaretler yalnızca etikettir.** Her olay için ✓ doğru / ✗ yanlış alarm + gerçek sınıf düzeltmesi, ve "kaçan hedef vardı" işareti. Hiçbir eşiği canlı değiştirmez; `data/snapshots/<oturum>/marks.jsonl`'a klibin **bölünme rolüyle** yazılır. `test` rollü klibin işareti karantinaya alınır (kural 11) ve ekranda panel kırmızıya döner. İşaretler HTTP ile oturum kimliğine yazılır, bu yüzden **klip bittikten sonra da** kaydedilir. İşaretlerden yanlış alarm/saat **hesaplanmaz** — kaçan alarm işaretlenemediği için oran iyimser olur; yalnızca precision ölçülebilir. | `src/airews/eval/video_roles.py`, `experiments/E-marks/marks_to_labels.py` |
| Radar sekmesinin replay modu | Canlı oturum `data/sessions/<id>/radar.jsonl`'a kaydedilir ve aynı sayfada REPLAY rozetiyle oynatılır. Kayıt git'e girmez. SC6'nın replay yarısı böylece geri geldi; MP4 yedeği hâlâ yok (ekran kaydı). | `src/airews/stream/radar_replay.py` |
| Radar karesindeki CFAR + morfoloji + etiketleme | Sentetik radar karesi üzerinde çalışır. Yalnızca gürültü karesinde ampirik Pfa 1,03e-4 (nominal 1e-4), yanlış plot 0/500 kare. | `tests/unit/test_radar_chain_near_range.py` |
| Videodaki nesne sınıfı | Görsel (RGB) sınıflandırıcı; sonuçlar sürümüne göre `docs/reports/` altında. Sınıf güvenilir değilse menzil tahmin edilmez ("menzil bilinmiyor"). | ADR-005, ADR-008 |
| Demo'nun kare hızı | 4K klipte kare başına 224 ms -> **63,5 ms** (tavan 4,5 -> 15,7 kare/s), 720p'de 68,9 -> 49,2 ms. İki değişiklik: atlanan kareler `grab()` ile (bit-özdeş), ve demo'ya özel `fast_upload` (uint8'i GPU'da float'a çevirir; kutular <= 2,4e-4 piksel, skorlar <= 2,2e-6 kayar, etiket değişmedi). `fast_upload` **yalnızca demoda** açıktır; bildirilen her dedektör sayısı varsayılan yolda üretildi. | ADR-010 ek maddesi 2026-12-05, `tests/unit/test_video_speed.py` |
| Tam kareli dedektör (demo varsayılanı) | **E-detector-v3**: Halmstad + AOD-4, 960 piksel giriş. Halmstad testi macro-F1 0,792 [0,719–0,854], AOD-4 testi 0,668 (bölünmeler arası yakın kopya sızıntısı nedeniyle **üst sınır**). Halmstad'a göre v1 daha iyiydi (0,825), ama v1 Halmstad dışında çöküyor (AOD-4 testi 0,102). Etiketsiz kliplerdeki davranış tablosu doğruluk iddiası değildir. | `experiments/E-detector-v3/RESULTS.md` |

Gerçek bir radar donanımı **yoktur**. Hiçbir sonuç saha performansı değildir.

## Süreç yönetimi

`scripts/run.ps1 start|stop|status|logs` demoyu başlatır, durdurur ve kayıtları `logs/` altında tutur
(Windows'ta `make` gerekmez). Port 8000. Dedektör CUDA gerektirir: betik `.venv-gpu` ortamını kullanır (torch 2.7.1+cu118; içinde fastapi/uvicorn kurulu olmalı). Ortam yoksa CPU'ya düşer, çok yavaştır.

## Kurulum

Gerekenler: Python 3.12, [uv](https://docs.astral.sh/uv/), GNU make.

```
uv sync
make test
make lint
```

Windows'ta make yoksa bir kez kurun: `winget install GnuWin32.Make` veya `choco install make`. Make olmadan aynı komutlar `uv run python -m pytest -q` ve `uv run python -m ruff check .` ile çalışır.

## Komutlar

| Komut | Durum |
|---|---|
| `make test`, `make lint` | çalışıyor |
| `make sim CONFIG=...`, `make exp ID=E1`, `make demo`, `make web` | Step 1 |
| `make video VIDEO=...` | Step 5 |

## Belgeler

- Yol haritası: `docs/ROADMAP.md`
- Proje kuralları: `CLAUDE.md`
- Kapsam çiti (yapmadıklarımız ve ölçülmüş sınırlar): `docs/SCOPE-FENCE.md`
- Veri kartları: `docs/data_cards/`, lisanslar: `docs/LICENSES.md`

## Veri ve atıf

Veriler `data/` altına indirilir ve git'e eklenmez.

KTH veri seti CC BY 4.0 lisanslıdır (Zenodo 10.5281/zenodo.5511912). Atıf: A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE Radar Conference (RadarConf22), 2022.
