# LinkedIn Post Draft — Bank Campaign Analytics (Statistical & Methodological Focus)

## العربية

أنهيت مؤخراً بناء وتوثيق مشروع **Bank Campaign Analytics** لتحليل بيانات الحملات التسويقية البنكية ونمذجة احتمالية اشتراك العملاء في الودائع لأجل بالاعتماد على **UCI Bank Marketing Dataset**، مع تركيز واضح على السلامة الإحصائية ومنع تسرب البيانات.

### أبرز الجوانب الإحصائية والمنهجية:
* **معالجة عدم التوازن في الفئة الهدفية:** يضم Dataset **41,188** سجل عميل بمعدل اشتراك إيجابي **11.27%** فقط؛ لذلك لم يُعتمد على الدقة الكلية وحدها، بل تم التركيز على **PR-AUC** إلى جانب **ROC-AUC** لتقييم القدرة التمييزية على الفئة الأقل عدداً بدقة.
* **منع تسرب البيانات (`Data Leakage Prevention`):** تم استبعاد متغير `duration` (مدة المكالمة) بالكامل لأن قيمته لا تتوفر إلا بعد انتهاء الاتصال، بينما يتطلب استهداف العملاء عملياً اتخاذ القرار مسبقاً قبل بدء المكالمة.
* **اختبارات الفرضيات والارتباط الإحصائي:** أُجريت اختبارات للفروق العددية بين المجموعات (`numeric_group_tests.csv`) واختبارات الارتباط للمتغيرات الفئوية (`categorical_association_tests.csv`) جنباً إلى جنب مع الإحصاءات الوصفية (`descriptive_statistics.csv`) وتقرير جودة البيانات (`data_quality_report.csv`).
* **مقارنة النماذج والأهمية النسبية:** تفوّق نموذج **Random Forest** مسجلاً:
  * **PR-AUC: 0.4906**
  * **ROC-AUC: 0.8043**
  مع استخراج أهمية المتغيرات (`feature_importance.csv`) وترتيب العملاء الأعلى احتمالية للاشتراك (`top_scored_customers.csv`).

🔗 مستودع المشروع والنتائج والرسوم البيانية على GitHub:
https://github.com/MohamedAhmedhub/bank-campaign-analytics

#DataScience #MachineLearning #StatisticalAnalysis #DataAnalytics #Python #RandomForest #BankingAnalytics

---

## English

I recently completed and documented **Bank Campaign Analytics**, an end-to-end analytical and machine learning workflow on the **UCI Bank Marketing Dataset** focused on statistical rigor, hypothesis testing, and leakage-free modeling for term-deposit subscriptions.

### Statistical & Methodological Highlights:
* **Imbalanced Target Evaluation:** Across **41,188** records with an **11.27%** positive subscription rate, model evaluation prioritized **PR-AUC** alongside **ROC-AUC** rather than relying on accuracy alone.
* **Leakage Prevention:** Excluded the `duration` feature because call duration is only observed after a call concludes, whereas campaign targeting requires pre-call decision-making.
* **Statistical Testing & Diagnostics:** Combined descriptive summaries (`descriptive_statistics.csv`) and data quality checks (`data_quality_report.csv`) with numeric group tests (`numeric_group_tests.csv`) and categorical association tests (`categorical_association_tests.csv`).
* **Model Performance & Prioritization:** **Random Forest** achieved the strongest performance with:
  * **PR-AUC: 0.4906**
  * **ROC-AUC: 0.8043**
  supported by feature importance rankings (`feature_importance.csv`) and scored customer prioritization (`top_scored_customers.csv`).

🔗 GitHub Repository (code, figures, and CSV outputs):
https://github.com/MohamedAhmedhub/bank-campaign-analytics

#DataScience #MachineLearning #StatisticalAnalysis #DataAnalytics #Python #RandomForest #BankingAnalytics
