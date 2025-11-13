## Запуск
```bash
pip install -r requirements.txt
jupyter notebook sales_forecast.ipynb
# Запустити всі комірки (Cell → Run All)

#data
Household Electric Power Consumption з UCI ML Repository.
Вимірювання споживання електроенергії в одному домогосподарстві з частотою дискретизації в одну хвилину протягом майже 4 років. Доступні різні величини електроенергії та деякі значення сублічильників.
Джерело: https://archive.ics.uci.edu/dataset/235
Ліцензія: CC BY 4.0
Автори: Hebrail, G., & Berard, A. (2012)

Використання:
    from data_loader import load_uci_energy_data
    df = load_uci_energy_data(resample='1H', limit_days=730)

## Очікуваний результат
Test
Модель збережена: `pipeline_rf.pkl`
Графіки: у ноутбуку

## [Петров П.О], 2025

### requirements.txt:
numpy==2.3.3
pandas==2.3.2
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn>=1.3.0
xgboost>=2.0.0
statsmodels>=0.14.0
joblib>=1.3.0
