# Kart dolandırıcılığı tespiti

[English](README.en.md)

30 sentetik kart işlemini risk puanına göre sırala, alarm eşiğini değiştir ve her işlemin puanını oluşturan etkenleri incele. Demo gerçek kart verisi, hesap veya ağ bağlantısı gerektirmez.

![Sentetik işlemlerde alarm eşiği](screenshot.png)

## Kararı Sen Ver

Saat 20.07’deki 8.640 TL tutarındaki işlemi önce puanını görmeden değerlendir. Aşağı kaydırdıkça dört ipucu açılır. Cihazı tanıdık kabul edersen puan 98’den 73’e, alarm sayısı 7’den 6’ya iner. Bu bir denemedir. İşlem ekranına yalnızca kararın taşınır. Asıl veriler değişmez.

İlk kararın ipuçlarını görmeden önceki seçimini gösterir. Son kararını verdikten sonra iki seçimi karşılaştırabilir ve etkili olan ipucunu belirtebilirsin. İlk adımı atlarsan karşılaştırma yapılmaz. Listeye yalnızca son kararın aktarılır. Hikâyeyi sıfırlamak işlem ekranındaki kararları silmez. Sayfayı yenilediğinde kararlar sıfırlanır.

**İşlemlere geç** bağlantısı hikâyeyi atlar. **Hikâye** düğmesiyle geri dönebilirsin. Eşik tercihin değişmez. Eşik 99 ise 98 puanlı işlem gizli kalır ve kararın korunur.

**Puan ve model** bölümünde kapasiteyi 3 yap. Üçüncü ve dördüncü işlem eşit puanda olduğu için 92 puanlık eşik dört işlem getirir. Yalnızca üç işlem incelenebiliyorsa eşitlikte önce gelen işlem seçilir.

## Çalıştırma

Python 3.14 ile test edildi. İlk kurulumda NumPy paketi gerekir.

```sh
python -m venv .venv
```

Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux

```sh
source .venv/bin/activate
```

```sh
python -m pip install numpy==2.5.5
python demo.py
```

[127.0.0.1:8771](http://127.0.0.1:8771/) adresini aç. Sunucuyu Ctrl+C ile durdur. Tek dosyalık sürüm için aşağıdaki komutu çalıştır ve oluşan HTML’yi doğrudan aç.

```sh
python demo.py --export .qa/Kart.html
```

## İnceleme akışı

1. **Eşik** görünümünde çizgiyi sürükle veya odaklayıp ok tuşlarını kullan. Puanı eşiğe eşit veya daha yüksek işlemler kuyruğa girer. 75 puanda 7, 92 puanda 4 alarm vardır.
2. Bir alarm noktasını seçip **İncele** düğmesine bas. Fişteki işlemi normal olarak değerlendir, işaretle veya sonraya bırak.
3. **Liste** görünümünde kararını değiştirebilirsin. Eşik değişince kararlar işlemle birlikte korunur. Sayfa yenilenince kararlar sıfırlanır. Tarayıcı yalnızca tema ve dil tercihini saklar.
4. İnceleme bitince **Bu kuyruğu sıfırla** yalnızca o anda eşiğe ulaşan işlemlerin kararlarını temizler. Eşiğin altındaki kararlar korunur.

## Puan nasıl hesaplanıyor?

| Etken | Puan |
| --- | --- |
| Tutar | Her tam 300 TL için 1, en fazla 30 |
| Yeni cihaz | 25 |
| İlk denemeden sonraki her deneme | 6, örnekte en fazla 30 |
| Yeni satıcı | 15 |

Örneğin 8.640 TL, yeni cihaz, altı deneme ve yeni satıcı toplam 98 puan eder (28 + 25 + 30 + 15). Puan bir kural toplamıdır. Dolandırıcılık olasılığı veya eğitilmiş model çıktısı olarak yorumlanamaz.

[demo.py](demo.py) puanları hesaplar ve [ranking.py](ranking.py) ile sıralar. Deneyin `rank_at_k` işlevi aynı sıralamayı kullanır. Eşitlikte kronolojik sıra korunur. Sabit kapasite ilk k işlemi alırken eşik görünümü sınırdaki tüm eşit puanları içerir.

## Deney sınırları

[Geçmiş deneylerde](docs/STACKING.md) son zaman dilimi birden fazla kez incelendi. Eski sonuçlar keşif amaçlıdır ve bağımsız başarı ölçümü sayılmaz. [fraud_experiment.py](fraud_experiment.py) bu tarihsel deneyi tekrarlar. Demo bu kodu veya geçmiş veri dosyalarını çalıştırmaz.

[holdout.py](holdout.py) yeni ölçüm için ayrı bir yol sunar. `train(development, observed_until=..., budget=...)` yalnızca geliştirme verisiyle lojistik regresyonu eğitir. Gözlem sınırı daha önce incelenen son dilimi de kapsamalıdır. `evaluate_once(future)` yalnızca bu sınırdan sonraki dönemi kabul eder. Tahminden önce dönemi yerel SQLite kaydına ayırır. Başarısız deneme de dönemi tüketir. Aynı zaman ekseninde tüm modeller için aynı kayıt dosyasını kullan. Kayıt silinirse veya değiştirilirse tekrar denetimi kaybolur.

Ham verinin yeniden dağıtım lisansı doğrulanmadı. Demo yalnızca kod içinde üretilen örnekleri içerir. Yeni bir bağımsız performans ölçümü yapılmadı.

## Testler

```sh
python -m pip install -r requirements-dev.txt -r requirements-optimization.txt
python -m pytest -q
```

[Test örnekleri](tests/test_demo.py) statik çıktıyı, eşit puanları, zaman sınırını ve çakışan değerlendirme dönemlerini sentetik verilerle kontrol eder.

İsteğe bağlı [tarayıcı testi](tests/review.cjs) için Node.js ve Playwright gerekir. Windows'ta Edge, diğer sistemlerde Playwright Chromium kullanılır. Test, dışa aktarılan dosyada karar aktarımını, filtreleri ve sıfırlamayı 360 ve 1280 pikselde sınar.

```sh
npm install --no-save --package-lock=false playwright
# Windows dışında: npx playwright install chromium
python demo.py --export .qa/Kart.html
node tests/review.cjs
```

## Lisans

Kod ve belgeler [MIT Lisansı](LICENSE) kapsamındadır. Üçüncü taraf bileşenlerin kendi lisansları geçerlidir. NAKI avatarı ve marka işaretleri bu lisansın dışındadır.
