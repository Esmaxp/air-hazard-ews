# airews: Hava sahası radar tehlike erken uyarı sistemi

Görüntü İşleme dersi projesi. Sentetik radar verisinden hava sahası tehlikelerini (korunan bölgeye drone girişi, drone ile insanlı hava aracı arasında güvenli mesafe kaybı) olay gerçekleşmeden önce tahmin eder ve kademeli uyarı üretir. Drone/kuş sınıflandırıcısı gerçek KTH 77 GHz radar kayıtlarıyla eğitilir ve test edilir. Sonuçlar yerel bir web arayüzünde canlı gösterilir.

Tüm sonuçlar simülasyonla doğrulanmış yöntemdir. Saha performansı iddia edilmez. Proje yalnızca sivil hava sahası koruması için tespit ve erken uyarı yapar.

## Dürüstlük notu: ne gerçek, ne simülasyon

| Parça | Durum | Kanıt |
|---|---|---|
| KTH 77 GHz gerçek radar kayıtlarında drone/kuş sınıflandırıcı | **Gerçek veri, çevrimdışı.** Çalışma anında demoda kullanılmaz. | validation makro-F1 0,9343 (kayıt bazlı bölünme), `docs/reports/kth-step1k-classifier.md` |
| Demodaki "Radar Simülasyonu" sekmesi | **Simülasyon.** Hedefler ve sınıfları bir senaryo dosyasından gelir (`configs/radar/sim_scenario_demo.json`), radar algılamamıştır; sekme alarm üretmez. Gerçek radar verisi gelince yalnızca `stream/radar_source.py` arayüzünün bir uygulaması değişir. Ekranda her zaman "SİMÜLASYON" şeridi vardır. | `src/airews/stream/chain2_radar.py` |
| Radar karesindeki CFAR + morfoloji + etiketleme | Sentetik radar karesi üzerinde çalışır. Yalnızca gürültü karesinde ampirik Pfa 1,03e-4 (nominal 1e-4), yanlış plot 0/500 kare. | `tests/unit/test_radar_chain_near_range.py` |
| Videodaki nesne sınıfı | Görsel (RGB) sınıflandırıcı; sonuçlar sürümüne göre `docs/reports/` altında. Sınıf güvenilir değilse menzil tahmin edilmez ("menzil bilinmiyor"). | ADR-005, ADR-008 |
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
