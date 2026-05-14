import json

# загрузка
with open("all_data_updated.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# удаление полей
fields_to_remove = ["open_now", "description","collected_at"]

for item in data:
    # удаление полей
    for field in fields_to_remove:
        item.pop(field, None)

# сохранение
with open("data_clean.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)