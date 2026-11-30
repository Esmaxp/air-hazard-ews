# airews: Hava sahası radar tehlike erken uyarı sistemi

Görüntü İşleme dersi projesi. Sentetik radar verisinden hava sahası tehlikelerini (korunan bölgeye drone girişi, drone ile insanlı hava aracı arasında güvenli mesafe kaybı) olay gerçekleşmeden önce tahmin eder ve kademeli uyarı üretir. Drone/kuş sınıflandırıcısı gerçek KTH 77 GHz radar kayıtlarıyla eğitilir ve test edilir. Sonuçlar yerel bir web arayüzünde canlı gösterilir.

Tüm sonuçlar simülasyonla doğrulanmış yöntemdir. Saha performansı iddia edilmez. Proje yalnızca sivil hava sahası koruması için tespit ve erken uyarı yapar.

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
- Veri kartları: `docs/data_cards/`, lisanslar: `docs/LICENSES.md`

## Veri ve atıf

Veriler `data/` altına indirilir ve git'e eklenmez.

KTH veri seti CC BY 4.0 lisanslıdır (Zenodo 10.5281/zenodo.5511912). Atıf: A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE Radar Conference (RadarConf22), 2022.
