# İlk 100 alarm için sıralama deneyi

41 yeni yapılandırma, iki kontrolle birlikte beş zaman sıralı doğrulama bloğunda karşılaştırıldı. LambdaMART ile önceki birleşimi bir araya getiren aday, ortalama Recall@100 değerini %84,1'den %84,7'ye çıkardı. Artış dördüncü doğrulama bloğundaki tek ek vakadan geldi. Bilinen son zaman bloğunda üç yaklaşım da ilk 100 alarmda 22 vakadan 16'sını yakaladı.

| Ölçüm | Random Forest | Önceki benzerlik birleşimi | LambdaMART birleşimi |
| --- | ---: | ---: | ---: |
| Doğrulama ortalama Recall@100 | %83,5 | %84,1 | **%84,7** |
| Bir saat etiket gecikmesiyle doğrulama Recall@100 | %81,9 | **%83,8** | %83,2 |
| Son blokta ilk 100 alarmda yakalanan | 16 / 22 | 16 / 22 | 16 / 22 |
| Son blok Average Precision | 0,7191 | **0,7242** | 0,7067 |
| Son blokta 500 alarmda yakalanan | 16 / 22 | 17 / 22 | **18 / 22** |
| Son blokta %90,9'un ilk görüldüğü sıra | 1.664 | **832** | 1.394 |
| Son blokta 2.000 alarmda yakalanan | 20 / 22 | 20 / 22 | **21 / 22** |

İlk 100 alarmda her yöntemin 84 alarmı dolandırıcılık dışı işlemlere gitti. LambdaMART birleşiminin 2.000 alarmda yakaladığı 21 vaka, %95,5 yakalama ve 1.979 yanlış alarma karşılık geliyor. Yaklaşık %90 yakalama için en kısa gözlenen inceleme kuyruğu önceki benzerlik birleşimindeydi. Bu yaklaşım bir saatlik etiket gecikmesinde de iki birleşim arasındaki en yüksek ortalama Recall@100 değerini gösterdi. Mevcut düşük kapasiteli kullanım senaryosunda önceki birleşim öncelikli aday.

## Denenen yöntemler

- **Doğrudan sıralama.** XGBoost LambdaMART, eğitim işlemlerini zaman sıralı yaklaşık 14.000 veya 28.000 satırlık gruplara ayırdı. Her eğitim grubunda bütün pozitif örnekler ve en çok 6.000 örneklenmiş negatif kullanıldı. MAP ve NDCG amaçları, 100 sıralama konumuna odaklanan eşleme yöntemiyle eğitildi. Model seçimi için sabit Recall@100 ve eşitlikte Average Precision kullanıldı. [XGBoost sıralama belgeleri](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)
- **Geçmiş işlemlere benzerlik.** Benzerlik özelliklerinde her işlemin karşılaştırma kümesi, kendi zaman bloğundan önceki verilerden oluşturuldu. Bir işlem, eğitim özelliği hesaplanırken kendisine komşu olamadı.
- **Parti komşuları ve sıralama birleştirme.** Komşu ve sıra özellikleri, kapanmış inceleme partisinin girdi değerlerini ve model skorlarını kullanır. Bu yöntemler parti sonu değerlendirmesi olarak yorumlanır. Seçilen birleşim, ham değişkenlerle eğitilmiş MAP sıralayıcı ile önceki benzerlik birleşiminin sıra numaralarını birleştirir.
- **İkinci alarm kuyruğu.** Sığ XGBoost modelinin geçmiş zaman bloklarında ilk inceleme kuyruğuna alamadığı fraud örnekleri ikinci modellerin eğitiminde kullanıldı. 100 alarm içinde 5 veya 15 yer ayıran kurallar denendi. Bu yöntemlerin hiçbiri önceki birleşimin doğrulama Recall@100 değerini geçmedi.

## Dayanıklılık ve veri sınırı

Kaynak projedeki bilinen son blokta yeni model seçilmedi. Seçim, beş doğrulama zaman bloğunda ortalama yakalama oranı ve eşitlikte AP ile kilitlendi. Son blok önceki deneylerde de ölçüldüğü için sonuç karşılaştırmalı bir ölçümdür. Yeni veri performansı için ayrı bir döneme ihtiyaç var. Her blok için yalnız daha önceki doğrulama sonuçlarıyla aday seçen mekanizmanın ikinci bloktan beşinci bloğa ortalama Recall@100 değeri %83,3 oldu. Aday tasarımı, bu bloklarla yürütülen önceki çalışmalardan yararlanmıştı.

Bir saatlik gecikme senaryosunda her doğrulama bloğundan önceki en yakın bir saatlik işlemler eğitim kümesinden çıkarıldı. Bu kontrol, etiketlerin gerçek bildirim gecikmesini ölçmüyor. Veri setinde kart veya işyeri kimliği bulunmadığından bu kimliklere dayalı geçmiş frekans ve işlem örüntüsü özellikleri kurulamadı.

Önceki birleşim doğrulamada ilk 100'de toplam 32 vakayı kaçırdı. Yeni sıralama ailesindeki herhangi bir adayın aynı blokta ilk 100'e taşıdığı kaçak vaka sayısı dört oldu. Bu sayı blok başına en iyi gözlemlerin kapsamını tarif eder. Tek bir modelin elde ettiği sonuç veya veri seti için teorik üst sınır değildir.

## Tekrar çalıştırma

~~~sh
python -m pip install -r requirements-optimization.txt
python rank_fraud.py select --device cuda
python residual_fraud.py select --device cpu
python evaluate_advanced.py
python -m pytest -q
~~~

Sıralama araması yerel RTX 4060 Ti üzerinde yürütüldü. Ayrılmış ikinci kuyruk deneyi CPU'da çalıştı. Komutlar sabitlenmiş creditcard.csv dosyasına ve önceki deneyin bağımlılıklarına dayanır. [Doğrulama ve gecikme özeti](../results/advanced-study.json) · [Sıralama adayları](../results/ranking/selection.json) · [İkinci kuyruk adayları](../results/residual/selection.json) · [Son blok ölçümleri](../results/ranking/comparison.json)
