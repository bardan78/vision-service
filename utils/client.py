import base64
import json
import time

import requests


def encode_image_to_base64(image_path):
    """Odczytuje obraz i koduje go do formatu Base64."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except FileNotFoundError:
        print(f"BŁĄD: Nie znaleziono pliku obrazu w ścieżce: {image_path}")
        return None
    except Exception as e:
        print(f"BŁĄD: Nie można odczytać lub zakodować obrazu: {e}")
        return None


class VisionServiceClient:
    """Klient do komunikacji z API serwisu Vision."""

    def __init__(self, api_url: str):
        self.api_url = api_url
        # Używamy sesji, aby zoptymalizować połączenia HTTP
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    def recognize(self, image_path: str) -> tuple[str | None, float | None]:
        """Wysyła obraz do rozpoznania i zwraca (wynik, czas_ms)."""
        base64_image = encode_image_to_base64(image_path)
        if not base64_image:
            return None, None

        payload = {
            "model": "fast-plate-ocr",
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}]}],
            "max_tokens": 50
        }

        try:
            start_time = time.time()
            response = self.session.post(self.api_url, data=json.dumps(payload))
            end_time = time.time()
            response.raise_for_status()

            response_json = response.json()
            duration_ms = (end_time - start_time) * 1000

            if response_json.get("choices"):
                assistant_message = response_json["choices"][0]["message"]["content"]
                cleaned_result = assistant_message.replace('_', '')
                return cleaned_result, duration_ms
            else:
                return "UNKNOWN", duration_ms

        except requests.exceptions.RequestException as e:
            print(f"BŁĄD KRYTYCZNY: Nie można połączyć się z serwerem API. {e}")
            return None, None
        except Exception as e:
            print(f"BŁĄD: Wystąpił nieoczekiwany problem: {e}")
            return None, None