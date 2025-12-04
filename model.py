import joblib

def load_model(filename='random_forest_regressor_model.pkl'):
    """Memuat model yang sudah dilatih dari file .pkl menggunakan try...except."""
    try:
        model = joblib.load(filename)
        return model
    except FileNotFoundError:
        # buat ketika file model tidak ditemukan atau ada error di sumber deployment
        print(f"Error: File model '{filename}' tidak ditemukan di server.")
        return None
    except Exception as e:
        # untuk menangkap error lain ketika saat memuat
        print(f"Error saat memuat model: {e}")
        return None