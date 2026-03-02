import pandas as pd
from utils.validators import validate_dataframe

def load_csv(path, name="csv"):
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")
    except Exception as e:
        raise RuntimeError(f"{name}: Failed to load CSV → {e}")

    validate_dataframe(df, name)
    return df


def load_excel(path, name="excel"):
    try:
        df = pd.read_excel(path)
    except Exception as e:
        raise RuntimeError(f"{name}: Failed to load Excel → {e}")

    validate_dataframe(df, name)
    return df