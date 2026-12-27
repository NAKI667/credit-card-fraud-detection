# İlk 100 alarm için yerel CPU karşılaştırması

Beş zaman sıralı doğrulama bloğunda 11 yeni yapılandırma karşılaştırıldı. Adaylar ortalama Recall@100 ile, eşitlikte ortalama Average Precision (AP) ile sıralandı. Her deney ailesinin seçimi kaydedildikten sonra yalnız seçilen aday bilinen son zaman bloğunda ölçüldü.

| Yöntem | Doğrulama Recall@100 | Doğrulama AP | Son blokta 100 alarm | Son blok AP | Gözlenen %90,9 için ilk sıra |
| --- | ---: | ---: | ---: | ---: | ---: |
| Temel deneydeki Random Forest (önceki Windows çalıştırması) | %83,46 | 0,7676 | 16/22 | 0,7191 | 1.664 |
| Önceki Random Forest ve geçmiş benzerliği birleşimi | %84,06 | 0,7641 | 16/22 | 0,7242 | 832 |
| Önceki LambdaMART ve benzerlik birleşimi | %84,67 | 0,7791 | 16/22 | 0,7067 | 1.394 |
| Örneklemeli ExtraTrees | %84,67 | 0,7578 | 16/22 | 0,6977 | 1.361 |
| Sınıf yoğunluğu ve ExtraTrees sıralaması | %84,17 | 0,7700 | 17/22 | 0,6190 | 3.902 |

Sınıf yoğunluğu birleşimi bilinen son zaman bloğunda 100 alarmda bir ek vaka yakaladı. Bu blok için sonuç %77,27 recall, %17 precision ve 83 yanlış alarm. Aynı aday beş doğrulama bloğunun ikincisinde önceki LambdaMART birleşiminden iki vaka daha az yakaladı. İlk 100 alarmda önceki en iyi doğrulama oranını aşan aday çıkmadı. Örneklemeli ExtraTrees, doğrulama geri çağırmasında en iyi yöntemle eşitlendi ve daha düşük AP verdi. Ana deneyde seçilen Random Forest korundu.

Mac'te yeniden çalıştırılan temel deneyde Random Forest aynı 16/22 vakayı yakaladı. Son blokta AP 0,7145 ölçüldü. Tablodaki ilk üç satır önceki deneylerin karşılaştırma kayıtlarından alınmıştır.

%90,9 sütunu, bilinen son blokta 22 gerçek vakanın 20’sine ulaşılan ilk sırayı geriye dönük gösterir. Bu sıralar arasından yeni bir alarm kapasitesi seçilmedi. Aynı veri son bloğu önceki deneylerde de kullanıldı. Yeni dönemde performansı ölçmek için model ve alarm bütçesi test görülmeden sabitlenmiş ayrı zaman verisi gerekir.

## Deneyler

- **Örneklemeli ExtraTrees.** Üç torbanın her biri bütün eğitim pozitiflerini ve farklı bir negatif örneklemi gördü. Zor negatifler, ilgili işlemi hiç görmemiş torbaların puanlarından seçildi. Beş aday, normal örnekleme, %25 veya %50 zor negatif içeren örnekleme ve bunların sıra birleşimleriydi. Normal örnekleme beş blokta sırasıyla 22, 69, 19, 28 ve 46 vaka yakaladı.
- **Sınıf yoğunluğu ve ExtraTrees.** Her doğrulama bloğunda bileşen seçimi, dayanıklı ölçekleme ve Gaussian karışımlarını uydurma yalnız önceki eğitim bölümünde yapıldı. Uç değerlerin etkisini sınırlamak için öğrenilen bileşenler Student-t kuyruklarla puanlandı. Altı aday yoğunluk farkını tek başına veya ExtraTrees sıralamasıyla birleştirdi. Seçilen aday 16 değişken, pozitifler için 4 ve negatifler için 8 karışım bileşeni kullandı. Sıra ağırlıkları %75 yoğunluk ve %25 ExtraTrees’ti. Blok başına yakalamalar 22, 67, 19, 28 ve 46 oldu.

## Tekrar çalıştırma

Doğrulanmış `data/creditcard.csv` ile mevcut Python bağımlılıklarını kullanın.

```sh
python sampled_fraud.py trees --output results/cpu-study/trees --jobs 2
python sampled_fraud.py density --output results/cpu-study/density --jobs 2
```

[ExtraTrees doğrulama](../results/cpu-study/trees/selection.json) · [ExtraTrees son blok](../results/cpu-study/trees/comparison.json) · [Yoğunluk doğrulama](../results/cpu-study/density/selection.json) · [Yoğunluk son blok](../results/cpu-study/density/comparison.json) · [Önceki karşılaştırma](RANKING.md)
