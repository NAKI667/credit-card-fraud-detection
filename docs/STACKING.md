# Geçmiş tahminlerle işlem sıralaması

Katmanlı model ilk 100 alarmda daha fazla dolandırıcılık yakalamadı. Seçilen sıra birleşimi, beş doğrulama bloğunda önceki LambdaMART birleşimiyle aynı sayıda vaka yakaladı. Aynı Mac CPU karşılaştırmasında Average Precision (AP) arttı. Bilinen son blokta 100 alarmın sonucu 16/22, %90,9’a ulaşılan kuyruk ise 1.513 işlemdi.

| Yöntem | Doğrulama Recall@100 | Doğrulama AP | Son blokta 100 alarm | Son blok AP | %90,9 için gözlenen ilk sıra |
| --- | ---: | ---: | ---: | ---: | ---: |
| Önceki LambdaMART birleşimi, Windows CUDA kaydı | %84,67 | 0,7791 | 16/22 | 0,7067 | 1.394 |
| Aynı LambdaMART birleşimi, Mac CPU yeniden eğitimi | %84,67 | 0,7709 | 16/22 | 0,7180 | 1.409 |
| Geçmiş benzerliği birleşimi, Mac CPU | %84,06 | 0,7640 | 16/22 | 0,7221 | 850 |
| Alarm odaklı katman + LambdaMART, Mac CPU | %84,67 | 0,7785 | 16/22 | 0,7312 | 1.513 |

İlk 100’deki %84,67 doğrulama ortalaması, beş blokta sırasıyla 22, 69, 19, 28 ve 46 vakaya karşılık geliyor. Son blokta 16 vaka ve 84 yanlış alarm var. Yeni birleşimin son blok AP’si aynı Mac CPU kontrolünden 0,01325 yüksek, ilk 100 alarmda yakalama oranı %72,73. AP farkı ek vaka yakalama veya daha kısa inceleme kuyruğu sağlamadı. Mevcut ana yöntem korundu.

## Eğitim ve seçim

Dört sabit ilk katman kullanıldı. Bunlar LambdaMART birleşimi, Random Forest ve geçmiş benzerliği birleşimi, örneklemeli ExtraTrees ve sınıf yoğunluğu ile ExtraTrees birleşimiydi. İlk %20 sıcak başlangıç olarak ayrıldı. Onu izleyen iki zaman bloğunda yalnız önceden gerçekleşmiş işlemlerle eğitilen modellerden tahmin üretildi. Her dış doğrulama bloğunun ikinci katmanı, o bloğun başlamasından önce üretilmiş tahminlerle ve etiketlerle eğitildi. İzleyen dış bloklar bu geçmişe sırasıyla eklendi. Modeller kapanmış bir işlem partisini kendi içinde sıralar.

İkinci katman, sıraların logaritmik dönüşümüne negatif olmayan katsayılarla lojistik kayıp uyguladı. Her geçmiş blok ve her sınıf, kayıpta eşit ağırlık aldı. Tüm satırları kullanan adayın doğrulama ortalaması %84,42, AP’si 0,7817 oldu. En az bir ilk katman modelinde ilk 400 sıraya giren işlemler ve tüm geçmiş pozitiflere odaklanan aday da %84,42 yakaladı ve 0,7828 AP aldı. Alarm odaklı adayın eski LambdaMART ile sıra birleşimi, ortalama Recall@100 ve eşitlikte AP kuralıyla üç yeni adayın arasından seçildi. Bilinen son blok bu seçim kaydedildikten sonra karşılaştırıldı.

İlk katman yapılandırmaları önceki deneylerde aynı beş dış blok kullanılarak seçilmişti. İkinci katman her blok için ileriye dönük kuruldu ve bu blokların etiketleri kendi eğitiminde kullanılmadı. Beş blok üzerindeki karşılaştırma keşifsel kalır. Son blok da önceki deneylerde görülmüştü. Yeni dönem için performans iddiası, ayrı zaman verisiyle ve önceden sabitlenmiş alarm bütçesiyle sınanmalı. %90,9 için gözlenen sıra, son blok etiketlerinden geriye dönük hesaplandı.

## Tekrar çalıştırma

Doğrulanmış `data/creditcard.csv` ve `requirements-optimization.txt` bağımlılıkları ile çalışır. Mac çalıştırmasında Python 3.14.4, XGBoost 3.4.1 ve SciPy 1.18.1 kullanıldı.

```sh
python stacked_fraud.py --jobs 2
```

[Doğrulama ve katman ağırlıkları](../results/stacking/selection.json) · [Bilinen son blok karşılaştırması](../results/stacking/comparison.json) · [Arşivlenen LambdaMART sonuçları](RANKING.md)
