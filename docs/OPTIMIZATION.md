# Dolandırıcılık yakalama oranını artırma deneyi

Son zaman bloğunda 22 dolandırıcılık vardı. En az %90 yakalama için 20 işlem gerekiyordu. İlk 100 alarmda önceki Random Forest ve seçilen birleşim 16 vaka yakaladı. Aynı blokta %90,9'a ulaşan en kısa kuyruk, birleşimde 832 ve önceki modelde 1.664 işlemdi.

## Karşılaştırma

| Bilinen son zaman bloğu | Random Forest | Seçilen birleşim |
| --- | ---: | ---: |
| İlk 100 alarmda yakalanan | 16 / 22 | 16 / 22 |
| İlk 100 alarmda yakalama oranı | %72,7 | %72,7 |
| İlk 100 alarmda yanlış alarm | 84 | 84 |
| Average Precision | 0,7191 | 0,7242 |
| %90,9 yakalamanın ilk görüldüğü sıra | 1.664 | 832 |
| Bu sıraya kadar yanlış alarm | 1.644 | 812 |
| Doğrulamadan seçilen 2.000 alarmda yakalanan | 20 / 22 | 20 / 22 |

832 ve 1.664 işlem, son blok etiketleri üzerinden geriye dönük ölçüldü. Kapasite kararı için test öncesi ayrı bir kural uygulandı. 100, 150, 200, 300, 500, 1.000 ve 2.000 arasından beş doğrulama bloğunda ortalama yakalaması en az %90 olan ilk bütçe 2.000'di. Bu bütçenin doğrulama ortalaması %91,7 ve son blok isabeti %1,0 oldu. Son blokta 1.000 işlemle %90,9 görülmesi, bu bütçenin yeni veride de yeterli olacağını göstermez.

![İnceleme kapasitesine göre yakalanan dolandırıcılık](../results/optimization/capacity-comparison.png)

## Model seçimi

Aynı veri temizliği, zaman sınırları ve ayrılmış son blok kullanıldı. İlk beş ileriye dönük doğrulama bloğunda 46 yapılandırma karşılaştırıldı. Bunlar arasında XGBoost, CatBoost, sınıf dengeli ağaçlar, klasik sınıflandırıcılar, anomali puanı ve geçmişte etiketlenen işlemlere benzerlik tabanlı yöntemler vardı. XGBoost ve CatBoost araması yerel RTX 4060 Ti üzerinde CUDA ile yürütüldü.

En yüksek ortalama Recall@100 değerine göre seçilen yöntem, Random Forest sırasını %65 ve geçmiş etikete dayalı komşuluk puanının sırasını %35 ağırlıkla birleştirdi. Komşuluk modelinde kullanılan 10 bileşen ve ölçekleyici her katın eğitim verisinden çıkarıldı. Modelin beş katlık ortalama Recall@100 değeri %84,1, referansınki %83,5 oldu. Birleşim, doğrulamadaki dördüncü blokta bir ek vaka yakaladı. Diğer dört blokta yakalanan vaka sayıları aynıydı.

Seçim ve ikincil alarm bütçesi, son blok skorlanmadan kaydedildi. Bu blok önceki çalışmada kullanılmıştı. Sonuçlar, dondurulmuş iki yaklaşımın aynı bloktaki karşılaştırmasıdır. Bir vakanın sonucu değiştirmesi 4,55 yüzde puanına denk geliyor. %90,9'un yeni bir zaman döneminde geçerli olup olmadığı açık.

## Tekrar çalıştırma

~~~sh
python -m pip install -r requirements-optimization.txt
python tune_fraud.py select --device cuda
python tune_fraud.py calibrate --device cuda
python tune_fraud.py compare --device cuda
~~~

Komutlar aynı doğrulanmış creditcard.csv dosyasını kullanır. CPU çalıştırması için üç aşamada da --device cpu kullanılabilir. CPU ve GPU aramaları farklı aday sıraları üretebilir. CatBoost'un GPU eğitimi küçük tekrarlama farkları gösterebilir. İlk turdaki 38 adayın doğrulama ölçümleri korunarak sekiz ek benzerlik adayı incelendi. Baştan çalıştırma, 46 adayın tamamını aynı beş blokta karşılaştırır.

[Katlar, adaylar ve kapasite seçimi](../results/optimization/selection.json) · [Son blok ölçümleri](../results/optimization/comparison.json) · [XGBoost CUDA belgeleri](https://xgboost.readthedocs.io/en/stable/gpu/index.html) · [CatBoost GPU belgeleri](https://catboost.ai/docs/en/features/training-on-gpu)
