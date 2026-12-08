import math
from pathlib import Path

import joblib
import pandas as pd


def get_number(prompt):
    while True:
        value = input(prompt)
        try:
            number = float(value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue
        if not math.isfinite(number):
            print("유효한 숫자로 입력해 주세요.")
            continue
        return number


def main():
    model_path = Path(__file__).resolve().parent / "energy_model.joblib"
    model = joblib.load(model_path)

    temperature = get_number("주변 온도 (°C): ")
    vacuum = get_number("배기 진공 (cm Hg): ")
    pressure = get_number("대기압 (mbar): ")
    humidity = get_number("상대습도 (%): ")

    features = pd.DataFrame(
        [[temperature, vacuum, pressure, humidity]],
        columns=["AT", "V", "AP", "RH"],
    )
    power_mw = float(model.predict(features)[0])

    print(f"\n예상 순출력: {power_mw:.2f} MW")
    print("같은 출력으로 계속 가동한다고 가정할 때")
    print(f"하루 예상 발전량: {power_mw * 24:.2f} MWh")
    print(f"30일 예상 발전량: {power_mw * 720:.2f} MWh")


if __name__ == "__main__":
    main()
