"""
data.py
==============
Модуль для завантаження та препроцесингу датасету 
Individual Household Electric Power Consumption з UCI ML Repository.

Джерело: https://archive.ics.uci.edu/dataset/235
Ліцензія: CC BY 4.0
Цитування: Hebrail, G., & Berard, A. (2012)

Використання:
    from data_loader import load_uci_energy_data
    df = load_uci_energy_data(resample='1H', limit_days=730)
"""

import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo


def load_uci_energy_data(resample='1H', limit_days=None, verbose=True):
    """
    Завантажує датасет Individual Household Electric Power Consumption з UCI.
    
    Параметри:
        resample (str): частота ресемплування ('1H'=годинна, '1D'=добова, None=хвилинна)
        limit_days (int, optional): обмежити кількість днів (для швидкості)
        verbose (bool): виводити інформацію про завантаження
    
    Повертає:
        pd.DataFrame: датафрейм з колонками ['Datetime', 'PJME_MW']
                      (PJME_MW = Global_active_power для сумісності з ноутбуком)
    
    Приклад:
        >>> df = load_uci_energy_data(resample='1H', limit_days=365)
        >>> print(df.head())
               Datetime      PJME_MW
        0  2006-12-16  4.216667
        1  2006-12-17  5.360000
        ...
    """
    
    if verbose:
        print("Завантаження датасету з UCI ML Repository...")
        print("Dataset ID: 235 (Individual Household Electric Power Consumption)")
    
    # Fetch dataset
    dataset = fetch_ucirepo(id=235)
    
    # Отримати features та targets
    X = dataset.data.features  # Date, Time, Global_active_power, etc.
    
    if verbose:
        print(f"Завантажено: {len(X)} записів")
        print(f"  Колонки: {list(X.columns)}")
    
    # Об'єднати Date та Time в один Datetime
    df = X.copy()
    
    # Перевірка формату Date/Time
    if 'Date' in df.columns and 'Time' in df.columns:
        # Формат: Date='16/12/2006', Time='17:24:00'
        df['Datetime'] = pd.to_datetime(
            df['Date'] + ' ' + df['Time'], 
            format='%d/%m/%Y %H:%M:%S',
            errors='coerce'
        )
    elif 'datetime' in df.columns:
        df['Datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    else:
        raise ValueError("Не знайдено колонок Date/Time або datetime")
    
    # Видалити рядки з невалідними датами
    df = df.dropna(subset=['Datetime'])
    
    # Вибрати колонку енергоспоживання (Global_active_power у кВт)
    if 'Global_active_power' in df.columns:
        power_col = 'Global_active_power'
    elif 'global_active_power' in df.columns:
        power_col = 'global_active_power'
    else:
        raise ValueError("Не знайдено колонку Global_active_power")
    
    # Перейменувати для сумісності з ноутбуком
    df = df[['Datetime', power_col]].copy()
    df.columns = ['Datetime', 'PJME_MW']
    
    # Обробка пропусків (? або NaN)
    df['PJME_MW'] = pd.to_numeric(df['PJME_MW'], errors='coerce')
    
    # Видалити пропуски
    initial_len = len(df)
    df = df.dropna(subset=['PJME_MW'])
    dropped = initial_len - len(df)
    
    if verbose and dropped > 0:
        print(f"Видалено {dropped} рядків з пропусками ({dropped/initial_len*100:.1f}%)")
    
    # Сортувати за часом
    df = df.sort_values('Datetime').reset_index(drop=True)
    
    # Обмежити кількість днів (для швидкості)
    if limit_days:
        end_date = df['Datetime'].min() + pd.Timedelta(days=limit_days)
        df = df[df['Datetime'] <= end_date].reset_index(drop=True)
        if verbose:
            print(f"Обмежено до {limit_days} днів")
    
    # Ресемплювання (якщо потрібно)
    if resample:
        if verbose:
            print(f"Ресемплювання до частоти {resample}...")
        
        df = df.set_index('Datetime')
        df = df.resample(resample).mean()  # Середнє за період
        df = df.reset_index()
        
        # Видалити NaN після ресемплювання
        df = df.dropna(subset=['PJME_MW'])
        
        if verbose:
            print(f"Після ресемплювання: {len(df)} записів")
    
    # Масштабування до МВт (якщо потрібно)
    # UCI датасет у кВт, помножимо на 1000 для схожості з реальним споживанням
    df['PJME_MW'] = df['PJME_MW'] * 1000
    
    if verbose:
        print(f"\nФінальний датасет:")
        print(f"Записів: {len(df)}")
        print(f"Період: {df['Datetime'].min()} до {df['Datetime'].max()}")
        print(f"Частота: {resample if resample else 'хвилинна'}")
        print(f"Середнє споживання: {df['PJME_MW'].mean():.0f} Вт")
        print(f"Діапазон: {df['PJME_MW'].min():.0f} - {df['PJME_MW'].max():.0f} Вт")
    return df


def get_dataset_info():
    """
    Повертає інформацію про датасет (metadata + variables).
    """
    dataset = fetch_ucirepo(id=235)
    
    print("="*60)
    print("METADATA")
    print("="*60)
    print(dataset.metadata)
    
    print("\n" + "="*60)
    print("VARIABLES")
    print("="*60)
    print(dataset.variables)
    
    return dataset.metadata, dataset.variables


# Тестування модуля (якщо запускати окремо)
if __name__ == "__main__":
    print("Тестування data_loader.py...\n")
    
    # Опція 1: Швидке завантаження (365 днів, годинна частота)
    df = load_uci_energy_data(resample='1H', limit_days=365, verbose=True)
    
    print("\n" + "="*20)
    print("ПРИКЛАД ДАНИХ")
    print("="*20)
    print(df.head(10))
    
    print("\n" + "="*20)
    print("СТАТИСТИКА")
    print("="*20)
    print(df.describe())
    