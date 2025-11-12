## Запуск
```bash
pip install -r requirements.txt
jupyter notebook sales_forecast.ipynb
# Запустити всі комірки (Cell → Run All)

## Очікуваний результат
- Test MAE: ~2.3
- Модель збережена: `pipeline_rf.pkl`
- Графіки: у ноутбуку

## [Петров П.О], 2025

### requirements.txt:
numpy==1.24.3
pandas==2.0.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
joblib==1.3.2