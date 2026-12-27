"""Doğrulanmış deney kodundan kendi kendine çalışan analiz defteri üretir."""

import argparse
import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def build_notebook():
    source = (ROOT / "fraud_experiment.py").read_text(encoding="utf-8")
    ranking = (ROOT / "ranking.py").read_text(encoding="utf-8")
    source = source.replace("from ranking import risk_order", ranking)
    diagnostics = (ROOT / "diagnostics.py").read_text(encoding="utf-8")
    functions = {
        node.name: ast.get_source_segment(module, node)
        for module in (source, diagnostics)
        for node in ast.parse(module).body
        if isinstance(node, ast.FunctionDef)
    }
    imports_and_parameters = source[:source.index("\ndef sha256")].strip()
    cells = []

    def cell(kind, body):
        record = {
            "id": f"cell-{len(cells) + 1:02d}",
            "cell_type": kind,
            "metadata": {},
            "source": body.strip().splitlines(keepends=True),
        }
        if kind == "code":
            record.update(execution_count=None, outputs=[])
        cells.append(record)

    def code(*names):
        cell("code", "\n\n\n".join(functions[name] for name in names))

    cell("markdown", """# Credit Card Fraud Detection · Top-100 Alert Ranking

**Author:** NAKI

Bu defter, sabit inceleme bütçesi (`k = 100`) altında zaman sıralı kredi kartı dolandırıcılığı tespit deneyini baştan sona yürütür. Veri dosyası yoksa kod Kaggle'dan otomatik indirir ve SHA-256 özetini doğrular.

## 1. İş Problemi (Business Understanding)

Bir kart işleminin tutarı yüksekse ilk olarak o işlemi incelemek mantıklı gelebilir. Peki, bir ödeme güvenliği ekibi yalnızca **100 işleme** bakabilecekse en yüksek tutarlı 100 işlemi seçerek kaç dolandırıcılık vakasını yakalayabilir?

Bu sorudan yola çıkarak tutara göre yapılan sıralamayı üç sınıflandırma modeliyle karşılaştırdım. Her yöntemde en yüksek riskli ilk 100 işlem seçildi.

**Kaynaklar:** [ULB ve Worldline Veri Seti](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [Dal Pozzolo (2015) Doktora Tezi](https://dalpozz.github.io/static/pdf/Dalpozzolo2015PhD.pdf) · [Fraud Detection Handbook · Top-k Metrikleri](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_4_PerformanceMetrics/TopKBased.html) · [scikit-learn · TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
""")

    cell("code", """import importlib.util
import subprocess
import sys

# Temel bilimsel Python kütüphaneleri eksikse kur.
packages = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "matplotlib": "matplotlib"}
missing = [pkg for mod, pkg in packages.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *missing], check=True)

import matplotlib
import numpy as np
import pandas as pd
import sklearn

print(f"Hazır: numpy {np.__version__}, pandas {pd.__version__}, "
      f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}")
""")

    cell("markdown", """## 2. Veriyi Anlama ve Keşifsel Analiz (Data Understanding & EDA)

ULB ve Worldline’ın Kaggle’da yayımladığı veri setinde Eylül 2013’te Avrupa’da iki gün içinde yapılan 284.807 kart işlemi var. Bunların 492’si dolandırıcılık olarak işaretlenmiş. Yani her 1.000 işlemde ortalama ikiden az vaka var.

| Değişken | Ne ifade ediyor? |
| --- | --- |
| `Class` | Tahmin etmek istediğim sonuç. 1 dolandırıcılık, 0 normal işlem. |
| `Time` | İlk işlemden itibaren geçen süre (saniye). |
| `Amount` | İşlem tutarı. |
| `V1`–`V28` | Gizlilik amacıyla temel bileşen analizi (PCA) uygulanmış sayısal değişkenler. |

İleride test edeceğim işlemlere bakarak karar vermemek için dağılımları ilk eğitim döneminde inceledim. Değişkenlerin türlerini, özet istatistiklerini, eksik değerleri ve çeyrekler arası açıklığa (IQR) göre uçta kalan gözlemleri aşağıdaki tabloda gösterdim. Tutarı yüksek bir işlem tek başına hatalı kayıt sayılmaz. Bu yüzden uç değerleri korudum. `log(1 + Amount)` dönüşümünü de yalnızca grafiği okunabilir kılmak için kullandım.
""")

    cell("code", imports_and_parameters + "\nfrom sklearn.metrics import roc_auc_score, roc_curve")
    code("sha256", "fetch_csv", "prepare", "profile_initial_training")

    cell("markdown", """## 3. Veri Hazırlığı ve Zaman Sıralı Ayrım (Data Preparation)

Önce eksik ve sonlu olmayan değerleri, negatif süre ve tutarları kontrol ettim. Aynı işlemi ayırt edebileceğim bir işlem numarası yoktu. Bu yüzden zamanı, tutarı ve 28 bileşeni birebir aynı olan kayıtları tekrar kabul ettim. Bu bir varsayım. Kod, bu alanlar aynıyken sınıf etiketleri farklıysa duruyor.

Bu şekilde 1.081 kaydı çıkardım. Bunların 19’u dolandırıcılık olarak etiketlenmişti. Geriye **283.726 işlem ve 473 vaka** kaldı.

İşlemleri zamana göre sıraladım. İlk yaklaşık %40 ile eğitime başladım. Her seferinde sıradaki yaklaşık %10’luk bölümde modelleri karşılaştırdım, ardından o bölümü de eğitime kattım. Bunu beş kez yaptım. Aynı saniyedeki işlemleri bölmedim. Son %10’u model seçiminin dışında tuttum.

Modelin girdileri `Amount` ve `V1`–`V28`. Hepsi sayısal olduğu için kategorik kodlama gerekmedi. `Time` sıralamada, `Class` ise hedef olarak kullanıldı. Lojistik regresyonda `StandardScaler` her adımda yalnız o ana kadar eğitime giren kayıtlardan ortalama ve standart sapmayı öğrendi. Ağaçlarda ölçekleme yapmadım.
""")

    cell("markdown", """## 4. Modelleme (Modeling)

En basit karşılaştırma için işlemleri tutarına göre büyükten küçüğe sıraladım. Diğer üç yöntemde sıralamayı modelin dolandırıcılık için verdiği puana göre yaptım.

- **Lojistik regresyonu** değişkenleri birlikte değerlendiren doğrusal bir modelin ne kadar başarılı olduğunu görmek için seçtim.
- **Karar ağacını** farklı değişkenlere bağlı koşulları tek bir kural dizisiyle ifade edebildiği için kullandım.
- **Random Forest’ı** birden fazla ağacın tahminlerini birleştirmenin sıralamayı iyileştirip iyileştirmediğini görmek için seçtim. Bu modelde 64 ağacın verdiği olasılıkların ortalaması kullanılıyor.

Dolandırıcılık örnekleri az olduğu için eğitimde bu sınıfa daha fazla ağırlık verdim. Sentetik kayıt üretmedim. Tekrarlanabilirlik için üç modelde de `random_state=42` kullandım.
""")

    code("time_boundaries", "make_models", "split_summary", "train_and_score")

    cell("markdown", """## 5. Değerlendirme Ölçütleri (Evaluation Design)

İlk 100 işlemi seçtiğim için sabit bir olasılık eşiği kullanmadım. İki işlem aynı puanı alırsa sıralamada önce gelen işleme öncelik verdim.

**Recall@100** ile o dönemdeki dolandırıcılıkların ne kadarını yakaladığımı, **Precision@100** ile de incelemeye ayırdığım 100 işlemin kaçının gerçekten dolandırıcılık olduğunu ölçtüm. İkisinde de pay aynı. Sonucu değiştiren, yakaladığım vaka sayısını neye böldüğüm.

Modeli seçerken beş dönemin Recall@100 değerlerinin ortalamasını aldım. Her döneme eşit ağırlık verdim. Eşitlik olursa sıralamanın tamamındaki isabeti özetleyen **Average Precision (AP)** değerini kullanacak şekilde kodu hazırladım.

Son testte ilk 100 işlemi alarm kabul ederek karışıklık matrisini, doğruluğu (accuracy) ve F1 skorunu hesapladım. Farklı eşiklerdeki sonuçları da Precision–Recall ve ROC eğrileriyle gösterdim.
""")

    code("rank_at_k", "evaluate", "draw_figures", "run")
    code("alarm_diagnostics", "draw_diagnostics", "run_diagnostics")

    cell("markdown", """## 6. Deneyin Çalıştırılması ve EDA Çıktıları

İlk eğitim dönemindeki 113.489 işlemin medyan tutarı 25. En yüksek tutar ise 19.656,53. Grafikteki uzun sağ kuyruğun nedeni, az sayıdaki işlemin tutarının diğerlerinden çok daha yüksek olması. Bu grafikten yüksek tutarın dolandırıcılığa yol açtığı sonucuna varamam.
""")

    cell("code", """from IPython.display import Image, display
from urllib.error import HTTPError, URLError

data_path = Path("data/creditcard.csv")
try:
    fetch_csv(data_path)
except (HTTPError, URLError, TimeoutError) as error:
    raise RuntimeError(
        "Kaggle otomatik indirmesi başarısız. Kaynak bağlantısından creditcard.csv "
        "dosyasını indirip çalışma alanında data/creditcard.csv konumuna yükleyin "
        "ve bu hücreyi yeniden çalıştırın."
    ) from error

output = Path("results")


def show_eda(eda):
    print(f"İlk eğitim penceresi: {eda['rows']:,} işlem | {eda['frauds']} dolandırıcılık | "
          f"{eda['missing_cells']} eksik hücre")
    summary = pd.DataFrame.from_dict(eda["variables"], orient="index")
    display(summary[["dtype", "mean", "std", "min", "50%", "max", "iqr_outliers"]]
            .rename(columns={"dtype": "Tip", "50%": "Medyan", "iqr_outliers": "IQR dışı"})
            .round(3))
    display(Image(filename=str(output / "eda.png")))


metrics = run_diagnostics(data_path, output, jobs=min(4, os.cpu_count() or 1), on_eda=show_eda)
""")

    cell("markdown", """## 7. Doğrulama Sonuçları ve Model Seçimi

**Random Forest** beş dönemde ortalama %83,46, lojistik regresyon ise %82,57 Recall@100 elde etti. Aradaki fark bir yüzde puanından az. Üstelik AP’ye baktığımda lojistik regresyon 0,7761 ile Random Forest’ın (0,7676) önünde. Benim sorum ilk 100 işlemi ilgilendirdiği için başta belirlediğim ölçüte bağlı kaldım ve Random Forest’ı seçtim.

Karar ağacında ayrıca bir sıralama sorunu var. İkinci dönemde 100. sıradaki işlemle aynı puanı alan 366 işlem var. Hangilerinin ilk 100’e girdiği, eşit puanları nasıl sıraladığıma da bağlı.
""")

    cell("code", """dataset = metrics["dataset"]
print(f"Ham veri       : {dataset['raw_rows']:,} işlem, {dataset['raw_frauds']} dolandırıcılık, "
      f"{dataset['missing_cells']} eksik hücre")
print(f"Çıkarılan tekrar: {dataset['removed_rows']:,} işlem ({dataset['removed_frauds']} pozitif)")
print(f"Temiz veri     : {dataset['clean']['rows']:,} işlem, {dataset['clean']['frauds']} dolandırıcılık")

display(pd.DataFrame([
    {"Kat": fold["fold"], "Eğitim": fold["train"]["rows"],
     "Doğrulama": fold["validation"]["rows"], "Gerçek vaka": fold["validation"]["frauds"],
     "Başlangıç (sn)": int(fold["validation"]["start_seconds"]),
     "Bitiş (sn)": int(fold["validation"]["end_seconds"])}
    for fold in metrics["folds"]
]))

validation_summary = pd.DataFrame(metrics["validation_macro_mean"]).T.rename(index=LABELS)
validation_summary.columns = ["AP", "Precision@100", "Recall@100", "Ort. Yakalanan", "Ort. Yanlış Alarm"]
display(validation_summary.round(4))

fold_recall = pd.DataFrame([
    {"Kat": fold["fold"], "Gerçek vaka": fold["validation"]["frauds"],
     **{LABELS[key]: score["recall"] for key, score in fold["metrics"].items()}}
    for fold in metrics["folds"]
]).set_index("Kat")
print("Zaman katlarına göre Recall@100:")
display(fold_recall.round(4))

ties = metrics["folds"][1]["metrics"]["tree"]
print(f"Not: 2. katta Karar Ağacının sınır skorunda {ties['boundary_tie_size']} eşit işlem vardır "
      f"(yakalama aralığı {ties['hits_min_with_ties']}–{ties['hits_max_with_ties']} vaka).")
""")

    cell("markdown", """## 8. Nihai Test Bloğu Değerlendirmesi

Seçtiğim Random Forest’ı ayarlarını değiştirmeden testten önceki tüm işlemlerle tekrar eğittim. Son 28.376 işlemde 22 dolandırıcılık vardı. En yüksek tutarlı 100 işlemin arasında bu 22 vakadan hiçbiri yoktu. Modelin ilk 100’e aldığı işlemlerde ise **16 vaka** vardı.

Bu sonuçla Recall@100 = 16/22 ≈ **%72,73**, Precision@100 = 16/100 = **%16**. Geriye 84 yanlış alarm ve gözden kaçan 6 vaka kalıyor. Hiç alarm vermeseydim doğruluk %99,92 olacaktı ve 22 vakanın tamamını kaçıracaktım.

| Çalıştırma | AP | ROC-AUC |
| --- | ---: | ---: |
| Referans çalıştırma | 0,7191 | 0,9548 |
| Yerel tekrar | 0,7145 | 0,9543 |

Her iki çalıştırmada da ilk 100 işlemde aynı 16 vaka yakalandı; küçük AP ve ROC-AUC farkı ortam ve kütüphane sürümü farklılıklarından kaynaklanabilir.
""")

    cell("code", """selected = metrics["selected_model"]
test = metrics["test"]
best = metrics["test_metrics"][selected]
baseline = metrics["test_metrics"]["amount"]

display(pd.DataFrame([
    {"Yöntem": LABELS[key], "AP": score["average_precision"], "ROC AUC": score["roc_auc"],
     "Yakalanan": score["hits"], "Yanlış alarm": score["false_alerts"],
     "Kaçırılan": score["missed_frauds"], "Accuracy@100": score["accuracy"],
     "Precision@100": score["precision"], "Recall@100": score["recall"], "F1@100": score["f1"]}
    for key, score in metrics["test_metrics"].items()
]).round(4))

print(f"Son blok        : {test['rows']:,} işlem ve {test['frauds']} gerçek dolandırıcılık")
print(f"Seçilen model   : {LABELS[selected]} -> 100 alarmda {best['hits']}/{test['frauds']} vaka "
      f"({best['recall']:.1%}), {best['false_alerts']} yanlış alarm")
print(f"Tutar kuralı    : 100 alarmda {baseline['hits']}/{test['frauds']} vaka")
print(f"Hiç alarm yok   : Accuracy {test['all_negative_accuracy']:.2%} ama 0/{test['frauds']} vaka yakalanır")

for figure in ("confusion-matrix.png", "precision-recall.png", "roc.png", "alert-capacity.png"):
    display(Image(filename=str(output / figure)))
""")

    cell("markdown", """## 9. İş Kararı, Sınırlılıklar ve Etik

Sonuçlarda en çok dikkatimi çeken nokta, ilk 25 işlemden sonra 75 işlem daha incelemenin bu testte tek bir ek vaka bile kazandırmaması oldu. İlk 25’te 16 vaka ve 9 yanlış alarm vardı. 100’e çıktığımda yanlış alarm sayısı 84’e yükseldi.

İki günlük verinin son bölümünde sadece 22 vaka var. Üstelik 25 işlemin yeterli göründüğünü test sonucuna baktıktan sonra fark ettim. Bu yüzden sınırı doğrudan 25’e indirmezdim. Daha uzun bir dönemde 26–100. sıralarda kaç ek vaka bulunduğunu ve bu işlemleri incelemenin ne kadar sürdüğünü ölçerdim.

Modeli önce analistin hangi işleme bakacağına yardımcı olmak için kullanırdım. Yanlış bir alarm müşterinin kartının gereksiz yere bloke edilmesine yol açabilir. Böyle bir kararı analistin onayına bırakır, işlem bilgilerine erişimi incelemeyi yapan ekiple sınırlardım.

Veri Eylül 2013’e ait. Bugünkü işlemlerde aynı sonucu alacağımı söyleyemem. PCA’nın hangi kayıtlarla hesaplandığını doğrulayamıyorum. Ayrıca demografik bilgiler olmadığı için yanlış alarmların belirli müşteri gruplarında yoğunlaşıp yoğunlaşmadığını ölçemiyorum.
""")

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks" / "credit-card-fraud-detection.ipynb")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8")
