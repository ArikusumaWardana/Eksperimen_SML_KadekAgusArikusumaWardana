import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

def load_data(path):
    """
    Memuat data dari file CSV
    """
    data = pd.read_csv(path)
    return data

def clean_data(df):
    """
    Membersihkan data: drop ID, fix numerik, handle missing values
    """
    df = df.copy()
    
    # Drop kolom ID
    if 'customerID' in df.columns:
        df = df.drop(['customerID'], axis=1)
    
    # Fix TotalCharges (Object -> Numeric)
    # errors='coerce' mengubah string kosong menjadi NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Fill Missing Values dengan Median
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    
    return df

def encode_data(df):
    """
    Encoding data kategorikal dan target
    """
    df = df.copy()
    
    # Label Encoding untuk Target 'Churn' jika ada
    if 'Churn' in df.columns:
        le = LabelEncoder()
        df['Churn'] = le.fit_transform(df['Churn'])
    
    # One Hot Encoding untuk fitur kategorikal lain
    df = pd.get_dummies(df, drop_first=True)
    
    return df

def split_and_scale(df, target_col='Churn', test_size=0.2):
    """
    Memisahkan data menjadi Train/Test dan melakukan Scaling
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Mengembalikan dalam bentuk DataFrame agar kolomnya tetap ada (opsional, memudahkan debug)
    # atau array numpy
    return X_train_scaled, X_test_scaled, y_train, y_test

def main():
    # Definisikan path dataset raw
    dataset_path = '../Telco-Customer-Churn.csv'
    
    # Eksekusi Pipeline
    print("Loading data...")
    df = load_data(dataset_path)
    
    print("Cleaning data...")
    df_clean = clean_data(df)
    
    print("Encoding data...")
    df_encoded = encode_data(df_clean)
    
    print("Splitting and Scaling data...")
    X_train, X_test, y_train, y_test = split_and_scale(df_encoded)
    
    # --- UPDATE BAGIAN INI ---
    print("Menyimpan data hasil preprocessing...")
    
    # Nama folder output
    output_folder = 'telco_churn_preprocessing'
    
    # Buat folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Simpan ke CSV
    pd.DataFrame(X_train).to_csv(f'{output_folder}/X_train.csv', index=False)
    pd.DataFrame(X_test).to_csv(f'{output_folder}/X_test.csv', index=False)
    pd.DataFrame(y_train).to_csv(f'{output_folder}/y_train.csv', index=False)
    pd.DataFrame(y_test).to_csv(f'{output_folder}/y_test.csv', index=False)
    
    print(f"Proses Selesai! Data tersimpan di folder '{output_folder}'")

if __name__ == "__main__":
    main()