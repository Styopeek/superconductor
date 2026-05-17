import argparse
import os
from pathlib import Path
import requests

DEFAULT_IMAGE = Path("..") / "tests" / "tests_files" / "L32_D0.0821_V0.3536_tb0.7561_tp0.5453_tn0.0000_tpn0.0000_J0.2500_results.jpg"


def send_image_to_api(image_path: str):
    try:
        if not os.path.exists(image_path):
            print(f"Ошибка: файл '{image_path}' не найден")
            return

        with open(image_path, "rb") as f:
            files = {"file": (os.path.basename(image_path), f, "image/jpeg")}
            response = requests.post("http://127.0.0.1:8080/calculate-parameters", files=files)

        if response.status_code == 200:
            result = response.json()
            params = result["params"]
            print("\nРезультаты предсказания:")
            print(f"D : {params['D']:.4f}")
            print(f"V : {params['V']:.4f}")
            print(f"tb: {params['tb']:.4f}")
            print(f"tp: {params['tp']:.4f}")
        else:
            print(f"Ошибка сервера: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Произошла ошибка: {str(e)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Отправка изображения фазовой диаграммы на API")
    parser.add_argument("image_path", type=str, nargs="?", default=str(DEFAULT_IMAGE), help="Путь к изображению")
    args = parser.parse_args()
    send_image_to_api(args.image_path)
