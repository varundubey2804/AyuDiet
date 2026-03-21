import pandas as pd

def load_all_data():
    prakriti = pd.read_csv("data/Updated_Prakriti_With_Features.csv")
    ayurgenix = pd.read_csv("data/AyurGenixAI_Dataset.csv")
    food = pd.read_csv("data/IndianFoodDatasetCSV.csv")
    return prakriti, ayurgenix, food