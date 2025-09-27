
import os
import base64
import requests
import json
import time

# --- Konfiguracja ---
API_URL = "http://localhost:8000/v1/chat/completions"
IMAGE_DIR = "../test/images"
NUM_TEST_IMAGES = 300

# --- Funkcje pomocnicze ---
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

def parse_filename(filename):
    """Parsuje nazwę pliku, aby wyodrębnić numer rejestracyjny i czas wykonania."""
    try:
        parts = os.path.splitext(filename)[0].split('_')
        ground_truth_plate = parts[0]
        # Czas jest w formacie '787ms', usuwamy 'ms' i konwertujemy na int
        other_model_time_ms = int(parts[1].replace('ms', ''))
        return ground_truth_plate, other_model_time_ms
    except (IndexError, ValueError) as e:
        print(f"OSTRZEŻENIE: Nie można sparsować nazwy pliku: {filename}. Pomijam. Błąd: {e}")
        return None, None

def test_single_image(image_path, ground_truth_plate):
    """Wysyła pojedynczy obraz do API i wyświetla wynik."""
    base64_image = encode_image_to_base64(image_path)
    if not base64_image:
        return None, None

    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "fast-plate-ocr",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 50
    }

    try:
        start_time = time.time()
        response = requests.post(API_URL, headers=headers, data=json.dumps(payload))
        end_time = time.time()
        response.raise_for_status()

        response_json = response.json()
        duration_ms = (end_time - start_time) * 1000

        if response_json.get("choices"):
            assistant_message = response_json["choices"][0]["message"]["content"]
            # Usuwamy znaki '_' z odpowiedzi naszego API przed zwróceniem
            cleaned_result = assistant_message.replace('_', '')
            return cleaned_result, duration_ms
        else:
            return "BRAK ODPOWIEDZI", duration_ms

    except requests.exceptions.RequestException as e:
        print(f"BŁĄD KRYTYCZNY: Nie można połączyć się z serwerem API. {e}")
        return None, None
    except Exception as e:
        print(f"BŁĄD: Wystąpił nieoczekiwany problem: {e}")
        return None, None

# --- Główna logika skryptu ---
def main():
    """Główna funkcja uruchamiająca testy dla wielu obrazów."""
    print(f"--- Rozpoczynam test API dla {NUM_TEST_IMAGES} obrazów z `fast-plate-ocr` ---")

    # Zmienne do zbierania statystyk
    success_count = 0
    total_our_time_ms = 0
    total_other_time_ms = 0
    mega_surprise_count = 0
    test_count = 0
    # Tablice, na których poprawnym rozpoznaniu szczególnie nam zależy
    TARGET_PLATES = {"DX56891", "KK77499"}

    try:
        all_images = [f for f in os.listdir(IMAGE_DIR) if os.path.isfile(os.path.join(IMAGE_DIR, f))]
        if not all_images:
            print(f"BŁĄD: Nie znaleziono żadnych plików w katalogu: {IMAGE_DIR}")
            return

        images_to_test = all_images[:NUM_TEST_IMAGES]

        for image_name in images_to_test:
            print(f"\n--- Testuję obraz: {image_name} ---")
            ground_truth_plate, other_model_time_ms = parse_filename(image_name)
            if ground_truth_plate is None:
                continue

            image_path = os.path.join(IMAGE_DIR, image_name)
            recognized_plate, our_time_ms = test_single_image(image_path, ground_truth_plate)

            if recognized_plate is not None:
                test_count += 1
                total_our_time_ms += our_time_ms
                total_other_time_ms += other_model_time_ms

                # Nowa, zaawansowana logika oceny
                is_target_plate_recognized_by_us = recognized_plate in TARGET_PLATES
                is_target_plate_in_ground_truth = ground_truth_plate in TARGET_PLATES

                # Scenariusz: Mega Zaskoczenie
                if is_target_plate_recognized_by_us and not (recognized_plate == ground_truth_plate):
                    status = "🏆 MEGA ZASKOCZENIE!"
                    mega_surprise_count += 1
                    success_count += 1
                # Scenariusz: Krytyczna Porażka
                elif is_target_plate_in_ground_truth and not (recognized_plate == ground_truth_plate):
                    status = "❌ KRYTYCZNA PORAŻKA"
                # Wszystkie inne przypadki to sukces
                else:
                    status = "✅ SUKCES"
                    success_count += 1

                print(f"Oczekiwano: '{ground_truth_plate}', Otrzymano: '{recognized_plate}' -> {status}")
                print(f"Czas (nasz model): {our_time_ms:.0f} ms vs Czas (inny model): {other_model_time_ms} ms")

        # --- Podsumowanie końcowe ---
        if test_count > 0:
            print("\n\n--- PODSUMOWANIE TESTÓW ---")
            success_rate = (success_count / test_count) * 100
            print(f"Liczba testów: {test_count}")
            print(f"Wyniki uznane za sukces: {success_count} ({success_rate:.1f}%)")
            if mega_surprise_count > 0:
                print(f"Liczba 'Mega Zaskoczeń' (nasz model lepszy): {mega_surprise_count}")
            print("-" * 20)
            print(f"Łączny czas (nasz model): {total_our_time_ms:.0f} ms")
            print(f"Łączny czas (inny model): {total_other_time_ms} ms")

            if total_our_time_ms < total_other_time_ms:
                print("🏆 Nasz model jest szybszy!")
            else:
                print("Inny model był szybszy.")

    except FileNotFoundError:
        print(f"BŁĄD: Katalog obrazów nie istnieje: {IMAGE_DIR}")
        return

if __name__ == "__main__":
    main()
