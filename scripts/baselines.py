import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MultiLabelBinarizer


def baseline_predictions(train, target):
    """Предсказания без нейросети, все учится на train."""
    kcal, mass = train["total_calories"], train["total_mass"]
    result = pd.DataFrame(index=target.index)
    result["среднее train"] = kcal.mean()
    result["медиана train"] = kcal.median()

    line = np.polyfit(mass, kcal, 1)
    result["прямая по массе"] = np.polyval(line, target["total_mass"])

    encoder = MultiLabelBinarizer().fit(pd.concat([train["ingr_list"], target["ingr_list"]]))

    def shares(part):
        # граммов по ингредиентам нет, считаю, что всех поровну
        x = encoder.transform(part["ingr_list"]).astype(float)
        return x / x.sum(1, keepdims=True)

    ridge = Ridge(alpha=3.0).fit(shares(train), kcal / mass, sample_weight=mass)
    result["Ridge: состав и масса"] = ridge.predict(shares(target)) * target["total_mass"]
    return result


def baseline_mae(train, target):
    pred = baseline_predictions(train, target)
    return pred.sub(target["total_calories"], axis=0).abs().mean().rename("MAE")
