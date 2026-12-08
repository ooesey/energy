import math
from pathlib import Path

import joblib
import pandas as pd


def get_number(prompt, positive=False):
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
        if positive and number <= 0:
            print("0보다 큰 숫자를 입력해 주세요.")
            continue
        return number


def get_conditions(label=""):
    temperature = get_number(f"{label}주변 온도 (°C): ")
    vacuum = get_number(f"{label}배기 진공 (cm Hg): ")
    pressure = get_number(f"{label}대기압 (mbar): ")
    humidity = get_number(f"{label}상대습도 (%): ")
    features = pd.DataFrame(
        [[temperature, vacuum, pressure, humidity]],
        columns=["AT", "V", "AP", "RH"],
    )
    return features


def predict_power(model, label=""):
    return float(model.predict(get_conditions(label))[0])


def calculate_generation(model):
    power_mw = predict_power(model)

    print(f"\n예상 순출력: {power_mw:.2f} MW")
    print("같은 출력으로 계속 가동한다고 가정할 때")
    print(f"하루 예상 발전량: {power_mw * 24:.2f} MWh")
    print(f"30일 예상 발전량: {power_mw * 720:.2f} MWh")


def compare_conditions(model):
    power_a = predict_power(model, "조건 A - ")
    power_b = predict_power(model, "조건 B - ")
    shown_a = f"{power_a:.2f}"
    shown_b = f"{power_b:.2f}"

    print(f"\n조건 A 예상 순출력: {shown_a} MW")
    print(f"조건 B 예상 순출력: {shown_b} MW")

    value_a = float(shown_a)
    value_b = float(shown_b)
    if value_a == value_b:
        print("조건 A와 조건 B의 예상 순출력은 같습니다.")
    elif value_a > value_b:
        print(f"조건 A의 출력이 {value_a - value_b:.2f} MW 더 높습니다.")
    else:
        print(f"조건 B의 출력이 {value_b - value_a:.2f} MW 더 높습니다.")


def calculate_required_hours(model):
    power_mw = predict_power(model)
    target_mwh = get_number("목표 발전량 (MWh): ", positive=True)

    print(f"\n예상 순출력: {power_mw:.2f} MW")
    if power_mw <= 0:
        print("예상 순출력이 0 이하이므로 필요한 가동 시간을 계산할 수 없습니다.")
        return

    hours = target_mwh / power_mw
    print(
        "동일한 출력으로 계속 가동한다고 가정할 때, "
        f"목표 발전량까지 필요한 시간은 {hours:.2f}시간입니다."
    )


def main():
    print("1. 발전 출력 예측 및 기간별 발전량 계산")
    print("2. 두 운전 조건의 예상 순출력 비교")
    print("3. 목표 발전량까지 필요한 가동 시간 계산")
    while True:
        choice = input("기능을 선택하세요 (1/2/3): ")
        if choice in ("1", "2", "3"):
            break
        print("1, 2, 3 중에서 선택해 주세요.")

    model_path = Path(__file__).resolve().parent / "energy_model.joblib"
    model = joblib.load(model_path)
    if choice == "1":
        calculate_generation(model)
    elif choice == "2":
        compare_conditions(model)
    else:
        calculate_required_hours(model)


if __name__ == "__main__":
    main()
